"""V12 独立真实机械臂激光跟踪仪数据集加载器（9 台物理机械臂 / 12 个评测序列，主口径 8 机 11 序）。

彻底剥离旧版 V8 目录路径假设，直接面向独立纯数据目录 `datasets/real/`：
```
datasets/real/
├── internal/               # 4 台内部实测机械臂（UR5、KR210 R2700-2、KR210 R3100、KR240 R3330）
├── open_source/            # 5 台公开实测机械臂
│   ├── kr300/              # KUKA KR300 R2500 ultra（SW1 / SW2 多负载）
│   ├── ipa_ur10/           # Fraunhofer IPA UR10 6-DoF（Series_B / C / D）
│   ├── romano_kuka_multiload/  # UNIMORE KUKA KR210 多负载（39/79/105 kg）
│   ├── tsinghua_ur5/       # 清华大学开源 UR5（1,020 点）
│   ├── alvin_ur10/         # Leica T-MAC UR10（80 点）
│   └── abb_irb120/         # ABB IRB 120（1,042 点）
└── nominal/
    ├── ur5.json            # UR5 标称运动学参数文件
    └── kuka_xacro/         # KUKA 官方 ROS .xacro 文件
```
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .kinematics import chain_frames, chart_log, gravity_torques, pose
from .types import Observation, Robot, Row, UnifiedRequestV12

GRAVITY_STANDARD = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
_LINK_MASS_FRAC = np.array([0.22, 0.30, 0.22, 0.12, 0.08, 0.06], dtype=np.float64)


def _dh_std_mat(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """标准 DH 齐次变换矩阵：Rz(theta) Tz(d) Tx(a) Rx(alpha)。"""
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def std_dh_to_pre_post(
    std_dh: list[tuple[float, float, float, float]],
    base_tf: np.ndarray | None = None,
    tool_tf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将标准 DH 参数列表转换为 (pre, post, axes, flange) 运动学链表示。"""
    pre = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    axes = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float64), (6, 3)).copy()
    for i, (a, alpha, d, toff) in enumerate(std_dh):
        pre[i] = _dh_std_mat(0.0, 0.0, 0.0, toff)
        post[i] = _dh_std_mat(a, alpha, d, 0.0)
    if base_tf is not None:
        pre[0] = np.asarray(base_tf, dtype=np.float64) @ pre[0]
    flange = np.eye(4, dtype=np.float64) if tool_tf is None else np.asarray(tool_tf, dtype=np.float64).copy()
    return pre, post, axes, flange


def _kabsch_se3(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch 刚体配准求解 R @ P[i] + t ~= Q[i]。"""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = qc - R @ pc
    return R, t


def _read_xlsx_sheet1_rows(path: Path) -> list[list[str]]:
    """基于 Python 标准库读取 .xlsx 工作簿中 sheet1 的全部行。"""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            rt = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in rt.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        rt = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        out: list[list[str]] = []
        for r in rt.findall(".//s:sheetData/s:row", ns):
            vals: list[str] = []
            for c in r.findall("s:c", ns):
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                if v is None:
                    vals.append("")
                elif t == "s":
                    vals.append(shared[int(v.text)])
                else:
                    vals.append(v.text or "")
            out.append(vals)
        return out


def _dh_mod_mat(alpha: float, a: float, d: float, theta: float) -> np.ndarray:
    ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    return np.array([
        [ct, -st, 0.0, a],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def chain_to_public_robot(
    pre: np.ndarray,
    post: np.ndarray,
    axes: np.ndarray,
    flange: np.ndarray,
    limits_rad: np.ndarray,
    total_mass_kg: float,
    payload_rating_kg: float,
    link_masses: np.ndarray | None = None,
) -> dict:
    """由 6R 运动学链参数构建符合 Robot.from_public 规范的公开机器人字典。"""
    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    axes = np.asarray(axes, dtype=np.float64)
    flange = np.asarray(flange, dtype=np.float64)
    limits_rad = np.asarray(limits_rad, dtype=np.float64)

    if link_masses is None:
        masses = np.maximum(float(total_mass_kg) * _LINK_MASS_FRAC, 0.5)
    else:
        masses = np.maximum(np.asarray(link_masses, dtype=np.float64), 0.1)

    coms = np.zeros((6, 3), dtype=np.float64)
    for i in range(5):
        coms[i] = 0.5 * (post[i] @ pre[i + 1])[:3, 3]
    coms[5] = 0.5 * (post[5] @ flange)[:3, 3]

    return {
        "nominal_chain": {
            "value": {
                "joint_pre_m": pre,
                "joint_post_m": post,
                "joint_axis_local": axes,
                "link6_to_flange_m": flange,
            },
            "mask": True,
        },
        "joint_limits_rad": {"value": limits_rad, "mask": True},
        "link_mass_kg": {"value": masses, "mask": True},
        "link_com_body_m": {"value": coms, "mask": True},
        "payload_rating_kg": {"value": float(payload_rating_kg), "mask": True},
    }


def chain_fk_all(
    q_rad: np.ndarray,
    pre: np.ndarray,
    axes: np.ndarray,
    post: np.ndarray,
    flange: np.ndarray,
) -> np.ndarray:
    """批量计算串联运动学链末端位姿矩阵 (N, 4, 4)。"""
    bodies, _, _ = chain_frames(q_rad, pre, axes, post)
    return bodies[:, -1] @ flange


def compute_denom_nm(robot: Robot) -> float:
    """计算柔顺度无量纲化特征力矩分母（单位：N*m）。"""
    f = robot.features
    pre = f[:72].reshape(6, 3, 4)
    post = f[72:144].reshape(6, 3, 4)
    flange = f[162:174].reshape(3, 4)
    weights = f[202:208]
    reach = np.r_[np.linalg.norm(pre[:, :3, 3], axis=1), np.linalg.norm(flange[:3, 3])]
    reach[1:] += np.linalg.norm(post[:, :3, 3], axis=1)
    length = max(float(reach.sum()), 1e-6)
    return float(weights.sum()) * 9.81 * length


def spatial_groups(q_rad: np.ndarray, tol_rad: float = 0.015) -> np.ndarray:
    """对邻近关节构型执行连通分量聚类（L_inf <= tol_rad），阻断同构型泄漏。"""
    n = len(q_rad)
    q_mod = np.mod(q_rad + np.pi, 2.0 * np.pi)
    tree = cKDTree(q_mod, boxsize=2.0 * np.pi)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in sorted(tree.query_pairs(tol_rad, p=np.inf)):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    roots = np.array([find(i) for i in range(n)], dtype=int)
    _, inv = np.unique(roots, return_inverse=True)
    return inv


@dataclass
class RealRobotDatasetV12:
    """单台真实机械臂实测序列统一数据结构。"""

    name: str
    display_name: str
    robot_public: dict
    robot: Robot
    q_rad: np.ndarray
    nominal_tcp_m: np.ndarray
    obs_pos_m: np.ndarray
    payload_kg: np.ndarray | None
    payload_com_m: np.ndarray | None
    batch_id: np.ndarray
    groups: np.ndarray
    fk_residual_mm: float
    denom_nm: float
    iso_repeatability_mm: float
    literature_stiffness_range_nm_rad: tuple[float, float]
    obs_rot_mats: np.ndarray | None = None
    source_kind: str = "internal"

    @property
    def raw_err_mm(self) -> np.ndarray:
        return 1000.0 * (self.obs_pos_m - self.nominal_tcp_m[:, :3, 3])

    @property
    def raw_rot_err_deg(self) -> np.ndarray | None:
        if self.obs_rot_mats is None:
            return None
        dR = np.einsum("nji,njk->nik", self.nominal_tcp_m[:, :3, :3], self.obs_rot_mats)
        return np.degrees(Rotation.from_matrix(dR).magnitude())


def _parse_csv(path: Path) -> list[dict]:
    for enc in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            with path.open(encoding=enc, newline="") as fh:
                return list(csv.DictReader(fh))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def _parse_kuka_xacro(xacro_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将官方 ROS kuka_experimental xacro 文件解析为 (pre, post, axes, flange, limits_rad)。"""
    def _xyz(s: str) -> np.ndarray:
        return np.array(
            [float(a) for a in s.replace("${pi/2}", str(np.pi / 2.0)).replace("${pi}", str(np.pi)).split()],
            dtype=np.float64,
        )

    def _origin(j) -> np.ndarray:
        a = j.find("origin")
        m = np.eye(4, dtype=np.float64)
        m[:3, 3] = _xyz(a.get("xyz"))
        m[:3, :3] = Rotation.from_euler("xyz", _xyz(a.get("rpy"))).as_matrix()
        return m

    tree = ET.parse(xacro_path)
    rev = [j for j in tree.iter("joint") if j.get("type") == "revolute"]
    if len(rev) != 6:
        raise ValueError(f"Expected 6 revolute joints in {xacro_path}, got {len(rev)}")
    pre = np.stack([_origin(j) for j in rev], axis=0)
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    axes = np.stack([_xyz(j.find("axis").get("xyz")) for j in rev], axis=0)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    limits = np.array(
        [[float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))] for j in rev],
        dtype=np.float64,
    )
    flange = _origin(next(j for j in tree.iter("joint") if j.get("name", "").endswith("-flange")))
    return pre, post, axes, flange, limits


def build_kr300_chain() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """经核验的精确 KUKA KR300 R2500 ultra 名义运动学链（Selingue et al., JIRS 2023）。"""
    pre = np.stack([
        _dh_mod_mat(0.0, 0.0, 0.675, 0.0),
        _dh_mod_mat(-np.pi / 2.0, 0.350, 0.0, 0.0),
        _dh_mod_mat(0.0, 1.150, 0.0, -np.pi / 2.0),
        _dh_mod_mat(-np.pi / 2.0, -0.041, 1.000, 0.0),
        _dh_mod_mat(np.pi / 2.0, 0.0, 0.0, 0.0),
        _dh_mod_mat(-np.pi / 2.0, 0.0, 0.240, np.pi),
    ], axis=0)
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    axes = np.array([
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    flange = np.eye(4, dtype=np.float64)
    flange[:3, 3] = np.array([0.164391, -0.043986, 0.048695], dtype=np.float64)
    limits = np.deg2rad(np.array([
        [-185.0, 185.0],
        [-140.0, -5.0],
        [-120.0, 155.0],
        [-350.0, 350.0],
        [-122.5, 122.5],
        [-350.0, 350.0],
    ], dtype=np.float64))
    return pre, post, axes, flange, limits


def load_kr300_real(real_root: Path, subworkspace: int = 1) -> RealRobotDatasetV12:
    """加载 KUKA KR300 R2500 ultra 多负载激光跟踪仪实测数据集（SW1 或 SW2）。"""
    real_root = Path(real_root)
    csv_path = real_root / "open_source" / "kr300" / f"subworkspace_{subworkspace}.csv"
    rows = _parse_csv(csv_path)
    q_rad = np.array([[float(r[f"Theta_{i} (rad)"]) for i in range(1, 7)] for r in rows], dtype=np.float64)
    payload_kg = np.array([float(r["Payload (kg)"]) for r in rows], dtype=np.float64)
    obs_pos_m = np.array([[float(r["X (mm)"]), float(r["Y (mm)"]), float(r["Z (mm)"])] for r in rows], dtype=np.float64) / 1000.0
    payload_com_m = np.broadcast_to(np.array([0.164391, -0.043986, 0.048695], dtype=np.float64), (len(rows), 3)).copy()

    pre, post, axes, flange, limits = build_kr300_chain()
    robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
    robot = Robot.from_public(robot_pub)
    nom_tcp = chain_fk_all(q_rad, pre, axes, post, flange)
    raw_rms = float(np.sqrt(np.mean(np.sum((1000.0 * (obs_pos_m - nom_tcp[:, :3, 3])) ** 2, axis=-1))))
    groups = spatial_groups(q_rad, tol_rad=0.015)
    batch_id = np.array([f"SW{subworkspace}_m{int(round(m))}" for m in payload_kg])

    return RealRobotDatasetV12(
        name=f"KR300_SW{subworkspace}",
        display_name=f"KUKA KR300 R2500 (SW{subworkspace})",
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_rad,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=obs_pos_m,
        payload_kg=payload_kg,
        payload_com_m=payload_com_m,
        batch_id=batch_id,
        groups=groups,
        fk_residual_mm=raw_rms,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=0.06,
        literature_stiffness_range_nm_rad=(2.0e5, 3.0e6),
        source_kind="open_source",
    )


def load_internal_real(real_root: Path, code: str) -> RealRobotDatasetV12:
    """加载 4 台内部实测真实机械臂之一（UR5、R2700、R3100、R3330）。"""
    real_root = Path(real_root)
    raw_dir = real_root / "internal"
    kuka_dir = real_root / "nominal" / "kuka_xacro"
    ur5_json = real_root / "nominal" / "ur5.json"

    if code == "UR5":
        files = [(raw_dir / "UR5_all.csv", "UR5_all")]
    elif code == "R2700":
        files = [(raw_dir / "KR210 R2700-2_data_all.csv", "R2700_all")]
    elif code == "R3100":
        r31_dir = raw_dir / "KR210-R3100-CSV"
        files = [
            (r31_dir / "建模数据1.csv", "batch1"),
            (r31_dir / "建模数据2.csv", "batch2"),
            (r31_dir / "建模数据3.csv", "batch3"),
            (r31_dir / "建模数据4.csv", "batch4"),
        ]
    elif code == "R3330":
        files = [
            (raw_dir / "kuka_kr240r3330_train.csv", "train"),
            (raw_dir / "kuka_kr240r3330_test.csv", "test"),
        ]
    else:
        raise ValueError(f"Unknown internal real robot code: {code}")

    q_list, p_nom_list, p_obs_list, rotvec_list, batch_list = [], [], [], [], []
    for fpath, bname in files:
        for row in _parse_csv(fpath):
            akeys = list("123456") if "1" in row else [f"a{i}" for i in range(1, 7)]
            q_list.append([float(row[k]) for k in akeys])
            p_nom_list.append([float(row[k]) for k in "xyz"])
            p_obs_list.append([float(row[k + "-real"]) for k in "xyz"])
            batch_list.append(bname)
            if code == "UR5":
                rotvec_list.append([float(row["TPC_R" + k]) for k in "xyz"])

    q_rad = np.deg2rad(np.asarray(q_list, dtype=np.float64))
    p_nom_m = np.asarray(p_nom_list, dtype=np.float64) / 1000.0
    p_obs_m = np.asarray(p_obs_list, dtype=np.float64) / 1000.0
    batch_id = np.asarray(batch_list)

    if code == "UR5":
        ur5_meta = json.loads(ur5_json.read_text(encoding="utf-8"))
        rz_pi = np.diag([-1.0, -1.0, 1.0, 1.0])
        root_m = rz_pi @ np.asarray(ur5_meta["root_body_to_base_matrix_m"], dtype=np.float64)
        pre = np.stack([np.asarray(jf["parent_to_joint_matrix_m"], dtype=np.float64) for jf in ur5_meta["joint_frames"]], axis=0)
        pre[0] = root_m @ pre[0]
        post = np.stack([np.linalg.inv(np.asarray(jf["child_to_joint_matrix_m"], dtype=np.float64)) for jf in ur5_meta["joint_frames"]], axis=0)
        axes = np.stack([np.asarray(jf["axis_in_joint_frame"], dtype=np.float64) for jf in ur5_meta["joint_frames"]], axis=0)
        flange = np.asarray(ur5_meta["last_body_to_tcp_matrix_m"], dtype=np.float64)
        limits = np.deg2rad(np.asarray(ur5_meta["joint_limits_deg"], dtype=np.float64))
        masses = np.asarray(ur5_meta["native_physics_link_masses_kg"], dtype=np.float64)[:6]
        robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(masses.sum()), payload_rating_kg=5.0, link_masses=masses)
        fk_tcp = chain_fk_all(q_rad, pre, axes, post, flange)
        fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
        nom_tcp = np.broadcast_to(np.eye(4, dtype=np.float64), (len(q_rad), 4, 4)).copy()
        nom_tcp[:, :3, :3] = Rotation.from_rotvec(np.asarray(rotvec_list, dtype=np.float64)).as_matrix()
        nom_tcp[:, :3, 3] = p_nom_m
        disp, iso_rep, stiff_rng = "UR5", 0.10, (5.0e3, 8.0e4)
    else:
        meta = {
            "R2700": ("kr210_r2700_2_macro.xacro", "KUKA KR210 R2700-2", 1077.0, 210.0, 0.05, (1.5e5, 2.5e6)),
            "R3100": ("kr210_r3100_2_macro.xacro", "KUKA KR210 R3100", 1134.0, 210.0, 0.05, (1.5e5, 2.5e6)),
            "R3330": ("kr240_r3330_macro.xacro", "KUKA KR240 R3330", 2421.0, 240.0, 0.08, (2.0e5, 3.5e6)),
        }[code]
        xname, disp, mass_kg, rating_kg, iso_rep, stiff_rng = meta
        pre, post, axes, flange, limits = _parse_kuka_xacro(kuka_dir / xname)
        fk_flange = chain_fk_all(q_rad, pre, axes, post, flange)
        if code == "R3330":
            tr_mask = batch_id == "train"
            offset_m = np.einsum("nij,ni->nj", fk_flange[tr_mask, :3, :3], p_nom_m[tr_mask] - fk_flange[tr_mask, :3, 3]).mean(axis=0)
            flange = flange.copy()
            flange[:3, 3] = flange[:3, 3] + flange[:3, :3] @ offset_m
            fk_flange = chain_fk_all(q_rad, pre, axes, post, flange)
        fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_flange[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
        robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=mass_kg, payload_rating_kg=rating_kg)
        nom_tcp = fk_flange.copy()
        nom_tcp[:, :3, 3] = p_nom_m

    robot = Robot.from_public(robot_pub)
    groups = spatial_groups(q_rad, tol_rad=0.015)
    return RealRobotDatasetV12(
        name=code,
        display_name=disp,
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_rad,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=p_obs_m,
        payload_kg=None,
        payload_com_m=None,
        batch_id=batch_id,
        groups=groups,
        fk_residual_mm=fk_err_mm,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=iso_rep,
        literature_stiffness_range_nm_rad=stiff_rng,
    )


def load_tsinghua_ur5(open_root: Path) -> RealRobotDatasetV12:
    """加载清华大学开源 UR5 激光跟踪仪数据集（1,020 个位姿）。"""
    ur5_dh = [
        (0.0, np.pi / 2.0, 0.089159, 0.0),
        (-0.425, 0.0, 0.0, 0.0),
        (-0.39225, 0.0, 0.0, 0.0),
        (0.0, np.pi / 2.0, 0.10915, 0.0),
        (0.0, -np.pi / 2.0, 0.09465, 0.0),
        (0.0, 0.0, 0.0823, 0.0),
    ]
    d = Path(open_root) / "tsinghua_ur5"
    q_list, pt_list, dif_list, b_list = [], [], [], []
    for fname, btag in [
        ("3D_UR5_uncalibrated_grid_cleaned.csv", "grid"),
        ("3D_UR5_uncalibrated_random_cleaned.csv", "random"),
    ]:
        for row in _parse_csv(d / fname):
            q_list.append([float(row[f"joint_{i}"]) for i in range(1, 7)])
            pt_list.append([float(row["x_t"]), float(row["y_t"]), float(row["z_t"])])
            dif_list.append([float(row["x_dif"]), float(row["y_dif"]), float(row["z_dif"])])
            b_list.append(btag)
    q_rad = np.deg2rad(np.asarray(q_list, dtype=np.float64))
    p_nom_m = np.asarray(pt_list, dtype=np.float64) / 1000.0
    p_obs_m = (np.asarray(pt_list, dtype=np.float64) + np.asarray(dif_list, dtype=np.float64)) / 1000.0
    tool_tf = np.eye(4, dtype=np.float64)
    tool_tf[:3, 3] = np.array([-0.0000011, 0.0000902, 0.0310002], dtype=np.float64)
    pre, post, axes, flange = std_dh_to_pre_post(ur5_dh, tool_tf=tool_tf)
    limits = np.broadcast_to(np.array([-2.0 * np.pi, 2.0 * np.pi]), (6, 2)).copy()
    link_masses = np.array([3.7000, 8.3930, 2.2750, 1.2190, 1.2190, 0.1879], dtype=np.float64)
    robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(link_masses.sum()), payload_rating_kg=5.0, link_masses=link_masses)
    robot = Robot.from_public(robot_pub)
    fk_tcp = chain_fk_all(q_rad, pre, axes, post, flange)
    fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
    nom_tcp = fk_tcp.copy()
    nom_tcp[:, :3, 3] = p_nom_m
    return RealRobotDatasetV12(
        name="Ext_UR5_Tsinghua",
        display_name="UR5 (Open: Tsinghua Laser Tracker)",
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_rad,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=p_obs_m,
        payload_kg=None,
        payload_com_m=None,
        batch_id=np.asarray(b_list),
        groups=spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=fk_err_mm,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=0.10,
        literature_stiffness_range_nm_rad=(5.0e3, 8.0e4),
        source_kind="open_source",
    )


def load_alvin_ur10(open_root: Path) -> RealRobotDatasetV12:
    """加载开源 UR10 Leica T-MAC 80 点实测数据集。"""
    ur10_dh = [
        (0.0, np.pi / 2.0, 0.1273, 0.0),
        (-0.612, 0.0, 0.0, 0.0),
        (-0.5723, 0.0, 0.0, 0.0),
        (0.0, np.pi / 2.0, 0.163941, 0.0),
        (0.0, -np.pi / 2.0, 0.1157, 0.0),
        (0.0, 0.0, 0.0922, 0.0),
    ]
    rows = _read_xlsx_sheet1_rows(Path(open_root) / "alvin_ur10" / "RobotCalibData.xlsx")
    arr = np.array([[float(x) for x in r[:16]] for r in rows[2:] if len(r) >= 16], dtype=np.float64)
    q_rad = arr[:, 1:7]
    p_obs_m = arr[:, 7:10] / 1000.0
    p_nom_m = arr[:, 10:13] / 1000.0
    tool_tf = np.eye(4, dtype=np.float64)
    tool_tf[:3, 3] = np.array([-0.122499, 0.0, 0.087003], dtype=np.float64)
    pre, post, axes, flange = std_dh_to_pre_post(ur10_dh, tool_tf=tool_tf)
    limits = np.broadcast_to(np.array([-2.0 * np.pi, 2.0 * np.pi]), (6, 2)).copy()
    link_masses = np.array([7.1, 12.7, 4.27, 2.0, 2.0, 0.365], dtype=np.float64)
    robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(link_masses.sum()), payload_rating_kg=10.0, link_masses=link_masses)
    robot = Robot.from_public(robot_pub)
    fk_tcp = chain_fk_all(q_rad, pre, axes, post, flange)
    fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
    nom_tcp = fk_tcp.copy()
    nom_tcp[:, :3, 3] = p_nom_m
    return RealRobotDatasetV12(
        name="Ext_UR10_TMAC",
        display_name="UR10 (Open: Leica T-MAC 80pt)",
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_rad,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=p_obs_m,
        payload_kg=None,
        payload_com_m=None,
        batch_id=np.array(["alvin_ur10"] * len(q_rad)),
        groups=spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=fk_err_mm,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=0.10,
        literature_stiffness_range_nm_rad=(1.0e4, 1.5e5),
        source_kind="open_source",
    )


def load_abb_irb120(open_root: Path) -> RealRobotDatasetV12:
    """加载 ABB IRB 120 开源数据集（1,042 个位姿）。"""
    abb_dh = [
        (0.0, -np.pi / 2.0, 0.290, 0.0),
        (0.270, 0.0, 0.0, -np.pi / 2.0),
        (0.070, -np.pi / 2.0, 0.0, 0.0),
        (0.0, np.pi / 2.0, 0.302, 0.0),
        (0.0, -np.pi / 2.0, 0.0, 0.0),
        (0.0, 0.0, 0.072, 0.0),
    ]
    rows = _read_xlsx_sheet1_rows(Path(open_root) / "abb_irb120" / "RobotCali-new.xlsx")
    arr = np.array([[float(x) for x in r[:10]] for r in rows[1:] if len(r) >= 10], dtype=np.float64)
    p_obs_m = arr[:, :3] / 1000.0
    q_rad = np.deg2rad(arr[:, 3:9])
    pre, post, axes, flange = std_dh_to_pre_post(abb_dh)
    limits = np.deg2rad(np.array([
        [-165.0, 165.0],
        [-110.0, 110.0],
        [-110.0, 70.0],
        [-160.0, 160.0],
        [-120.0, 120.0],
        [-400.0, 400.0],
    ], dtype=np.float64))
    robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=25.0, payload_rating_kg=3.0)
    robot = Robot.from_public(robot_pub)
    nom_tcp = chain_fk_all(q_rad, pre, axes, post, flange)
    raw_rms = float(np.sqrt(np.mean(np.sum((1000.0 * (p_obs_m - nom_tcp[:, :3, 3])) ** 2, axis=-1))))
    return RealRobotDatasetV12(
        name="Ext_ABB_IRB120",
        display_name="ABB IRB 120 (Open: IEEE TNNLS 2022)",
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_rad,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=p_obs_m,
        payload_kg=None,
        payload_com_m=None,
        batch_id=np.array(["abb_irb120"] * len(q_rad)),
        groups=spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=raw_rms,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=0.01,
        literature_stiffness_range_nm_rad=(1.5e4, 2.0e5),
        source_kind="open_source",
    )


def _read_ipa_semicolon_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        r = csv.reader(f, delimiter=";")
        hdr = [h.strip() for h in next(r)]
        rows = []
        for row in r:
            if len(row) < len(hdr):
                continue
            vals = []
            for x in row[: len(hdr)]:
                s = x.strip().replace(",", ".")
                try:
                    vals.append(float(s))
                except ValueError:
                    vals.append(np.nan)
            rows.append(vals)
    return hdr, np.asarray(rows, dtype=np.float64)


def load_ipa_ur10_6d(open_root: Path, series: str = "Series_C") -> RealRobotDatasetV12:
    """加载 Fraunhofer IPA UR10 6 自由度 Leica T-MAC 数据集（Series_B / C / D）。"""
    ur10_dh = [
        (0.0, np.pi / 2.0, 0.1273, 0.0),
        (-0.612, 0.0, 0.0, 0.0),
        (-0.5723, 0.0, 0.0, 0.0),
        (0.0, np.pi / 2.0, 0.163941, 0.0),
        (0.0, -np.pi / 2.0, 0.1157, 0.0),
        (0.0, 0.0, 0.0922, 0.0),
    ]
    fname_map = {
        "Series_B": "measurements_joint_configurations.csv",
        "Series_C": "measurements_random_poses.csv",
        "Series_D": "measurements_iso_cubes.csv",
    }
    sdir = Path(open_root) / "ipa_ur10" / series
    tm_f_init = np.loadtxt(sdir / "Trafo_TM_F_init.txt", dtype=np.float64)
    f_tm_init = np.linalg.inv(tm_f_init)
    f_tm_m = f_tm_init.copy()
    f_tm_m[:3, 3] /= 1000.0
    rz_pi = np.diag([-1.0, -1.0, 1.0, 1.0])
    pre, post, axes, flange = std_dh_to_pre_post(ur10_dh, base_tf=rz_pi, tool_tf=f_tm_m)
    limits = np.broadcast_to(np.array([-2.0 * np.pi, 2.0 * np.pi]), (6, 2)).copy()
    link_masses = np.array([7.1, 12.7, 4.27, 2.0, 2.0, 0.365], dtype=np.float64)
    robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(link_masses.sum()), payload_rating_kg=10.0, link_masses=link_masses)
    robot = Robot.from_public(robot_pub)

    cal_tf = np.loadtxt(sdir / "Trafo_TM_F_init_calib.txt", dtype=np.float64)
    m_tf_he = cal_tf @ f_tm_m
    he_hdr, he_arr = _read_ipa_semicolon_csv(sdir / "calibration_handeye.csv")
    he_idx = {c: i for i, c in enumerate(he_hdr)}
    he_p_f = he_arr[:, [he_idx["flange_x"], he_idx["flange_y"], he_idx["flange_z"]]]
    he_q_f = he_arr[:, [he_idx["flange_qx"], he_idx["flange_qy"], he_idx["flange_qz"], he_idx["flange_qw"]]]
    he_R_f = Rotation.from_quat(he_q_f).as_matrix()
    he_p_tm_nom = he_p_f + np.einsum("nij,j->ni", he_R_f, m_tf_he[:3, 3])
    he_R_tm_nom = np.einsum("nij,jk->nik", he_R_f, m_tf_he[:3, :3])
    he_p_lt = he_arr[:, [he_idx["measurement_x"], he_idx["measurement_y"], he_idx["measurement_z"]]] / 1000.0
    he_R_lt = Rotation.from_euler(
        "XYZ",
        he_arr[:, [he_idx["measurement_rx"], he_idx["measurement_ry"], he_idx["measurement_rz"]]],
        degrees=True,
    ).as_matrix()
    R_R_LT, t_R_LT = _kabsch_se3(he_p_lt, he_p_tm_nom)
    dR_he = np.einsum("ij,njk->nik", R_R_LT, he_R_lt)
    M_he = np.einsum("nji,njk->ik", dR_he, he_R_tm_nom)
    U_he, _, Vt_he = np.linalg.svd(M_he)
    R_off = U_he @ Vt_he
    if np.linalg.det(R_off) < 0:
        U_he[:, -1] *= -1.0
        R_off = U_he @ Vt_he

    hdr, arr = _read_ipa_semicolon_csv(sdir / fname_map[series])
    idx = {c: i for i, c in enumerate(hdr)}
    q_cols = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
    q_rad = arr[:, [idx[c] for c in q_cols]]
    goal_p_m = arr[:, [idx["Goal x"], idx["Goal y"], idx["Goal z"]]]
    goal_R = Rotation.from_euler(
        "xyz",
        arr[:, [idx["Goal roll"], idx["Goal pitch"], idx["Goal yaw"]]],
        degrees=False,
    ).as_matrix()
    nom_tcp = np.broadcast_to(np.eye(4, dtype=np.float64), (len(q_rad), 4, 4)).copy()
    nom_tcp[:, :3, :3] = goal_R
    nom_tcp[:, :3, 3] = goal_p_m

    fk_tcp = chain_fk_all(q_rad, pre, axes, post, flange)
    fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - goal_p_m)) ** 2, axis=-1))))

    meas_p_lt = arr[:, [idx["measurement_x"], idx["measurement_y"], idx["measurement_z"]]] / 1000.0
    meas_R_lt = Rotation.from_euler(
        "XYZ",
        arr[:, [idx["measurement_rx"], idx["measurement_ry"], idx["measurement_rz"]]],
        degrees=True,
    ).as_matrix()
    obs_pos_m = meas_p_lt @ R_R_LT.T + t_R_LT[None, :]
    obs_rot_mats = np.einsum("ij,njk,kl->nil", R_R_LT, meas_R_lt, R_off)

    return RealRobotDatasetV12(
        name=f"Ext_IPA_UR10_6D_{series}",
        display_name=f"UR10 6-DoF (Open: Fraunhofer IPA {series})",
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_rad,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=obs_pos_m,
        obs_rot_mats=obs_rot_mats,
        payload_kg=None,
        payload_com_m=None,
        batch_id=np.array([series] * len(q_rad)),
        groups=spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=fk_err_mm,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=0.10,
        literature_stiffness_range_nm_rad=(1.0e4, 1.5e5),
        source_kind="open_source",
    )


def load_romano_kuka_multiload(
    open_root: Path,
    xacro_path: Path,
    subset: str = "64pt_3load",
) -> RealRobotDatasetV12:
    """加载 UNIMORE 多负载 KUKA KR210 R2700 Prime 激光跟踪仪数据集（39/79/105 kg）。"""
    pre, post, axes, flange0, limits = _parse_kuka_xacro(xacro_path)
    flange = flange0.copy()
    flange[:3, 3] = flange0[:3, 3] + flange0[:3, :3] @ np.array([0.25, 0.0, 0.0], dtype=np.float64)
    R_goal = np.eye(3, dtype=np.float64)

    mroot = Path(open_root) / "romano_kuka_multiload" / "01_Dataset"
    if subset == "64pt_3load":
        files = [
            mroot / "Training_Dataset" / "64pt_payload_39kg.csv",
            mroot / "Training_Dataset" / "64pt_payload_79kg.csv",
            mroot / "Training_Dataset" / "64pt_payload_105kg.csv",
        ]
        ds_name = "Ext_KUKA_Romano_3Load"
        disp = "KUKA KR210 Multi-Load (Open: RCIM 2026, 39/79/105 kg)"
    elif subset == "216pt_6dir_39kg":
        files = [
            mroot / "Preliminary_Sensitivity_Analysis_Dataset" / "Design_Grid_Granularity_Datasets" / "216pt_6dir_1vel_1payload_39kg.csv"
        ]
        ds_name = "Ext_KUKA_Romano_216pt_6dir"
        disp = "KUKA KR210 216pt 6-Dir Repeats (Open: RCIM 2026)"
    elif subset == "100pt_lhs_39kg":
        files = [mroot / "Training_Dataset" / "100pt_LHS_for_model_evaluation.csv"]
        ds_name = "Ext_KUKA_Romano_100LHS"
        disp = "KUKA KR210 100pt LHS (Open: RCIM 2026)"
    else:
        raise ValueError(f"Unknown Romano KUKA subset: {subset}")

    cmd_list, mis_list, pay_list = [], [], []
    for fpath in files:
        with fpath.open("r", encoding="utf-8", errors="ignore") as fh:
            rows = list(csv.reader(fh))[2:]
        for r in rows:
            if len(r) >= 10 and r[0].strip():
                cmd_list.append([float(r[0]), float(r[1]), float(r[2])])
                mis_list.append([float(r[3]), float(r[4]), float(r[5])])
                pay_list.append(float(r[9]))

    cmd_m = np.asarray(cmd_list, dtype=np.float64) / 1000.0
    mis_m = np.asarray(mis_list, dtype=np.float64) / 1000.0
    pay_kg = np.asarray(pay_list, dtype=np.float64)

    u_cmd, inv = np.unique(cmd_m, axis=0, return_inverse=True)
    center = u_cmd.mean(axis=0)
    order = np.argsort(np.linalg.norm(u_cmd - center, axis=1))
    q_seed = np.array([0.0, -1.1, 1.8, 0.0, 0.4, 0.0], dtype=np.float64)
    u_q = np.zeros((len(u_cmd), 6), dtype=np.float64)
    solved: list[int] = []
    b_lo, b_hi = limits[:, 0].copy(), limits[:, 1].copy()

    for idx in order:
        p_t = u_cmd[idx]
        if not solved:
            q0 = q_seed.copy()
        else:
            prev_pts = u_cmd[solved]
            nn = solved[int(np.argmin(np.linalg.norm(prev_pts - p_t, axis=1)))]
            q0 = u_q[nn].copy()

        def _res_fn(q: np.ndarray) -> np.ndarray:
            T = chain_fk_all(q[None, :], pre, axes, post, flange)[0]
            dp = (T[:3, 3] - p_t) * 1000.0
            dR = Rotation.from_matrix(R_goal.T @ T[:3, :3]).as_rotvec() * 100.0
            return np.r_[dp, dR, 1e-4 * (q - q0)]

        sol = least_squares(_res_fn, q0, bounds=(b_lo, b_hi), ftol=1e-13, xtol=1e-13, gtol=1e-13)
        u_q[idx] = sol.x
        solved.append(int(idx))

    q_all = u_q[inv]
    nom_tcp = chain_fk_all(q_all, pre, axes, post, flange)
    fk_err = float(np.sqrt(np.mean(np.sum((1000.0 * (nom_tcp[:, :3, 3] - cmd_m)) ** 2, axis=1))))
    robot_pub = chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1069.0, payload_rating_kg=210.0)
    robot = Robot.from_public(robot_pub)

    return RealRobotDatasetV12(
        name=ds_name,
        display_name=disp,
        robot_public=robot_pub,
        robot=robot,
        q_rad=q_all,
        nominal_tcp_m=nom_tcp,
        obs_pos_m=mis_m,
        payload_kg=pay_kg,
        payload_com_m=np.broadcast_to(np.array([0.25, 0.0, 0.0], dtype=np.float64), (len(q_all), 3)).copy(),
        batch_id=np.array([f"m{int(round(m))}" for m in pay_kg]),
        groups=spatial_groups(q_all, tol_rad=0.015),
        fk_residual_mm=fk_err,
        denom_nm=compute_denom_nm(robot),
        iso_repeatability_mm=0.06,
        literature_stiffness_range_nm_rad=(1.0e6, 5.0e7),
        source_kind="open_source",
    )


def build_real_request(
    ds: RealRobotDatasetV12,
    sup_idx: np.ndarray,
    qry_idx: np.ndarray,
    *,
    include_load: bool = True,
    include_chain: bool = True,
    obs_pos_override_m: np.ndarray | None = None,
    payload_override_kg: np.ndarray | None = None,
    payload_com_override_m: np.ndarray | None = None,
) -> tuple[UnifiedRequestV12, np.ndarray]:
    """构建仅含 3D 位置观测的 UnifiedRequestV12 请求对象及查询集 3D 位置误差目标（mm）。"""
    sup_idx = np.asarray(sup_idx, dtype=int)
    qry_idx = np.asarray(qry_idx, dtype=int)
    obs_m = ds.obs_pos_m if obs_pos_override_m is None else np.asarray(obs_pos_override_m, dtype=np.float64)
    p_kg = ds.payload_kg if payload_override_kg is None else np.asarray(payload_override_kg, dtype=np.float64)
    p_com = ds.payload_com_m if payload_com_override_m is None else np.asarray(payload_com_override_m, dtype=np.float64)
    use_load = include_load and (p_kg is not None) and (p_com is not None)

    if include_chain:
        robot = ds.robot
    else:
        pub_nc = dict(ds.robot_public)
        pub_nc["nominal_chain"] = {"value": None, "mask": False}
        pub_nc["link_mass_kg"] = {"value": None, "mask": False}
        pub_nc["link_com_body_m"] = {"value": None, "mask": False}
        robot = Robot.from_public(pub_nc)

    def _make_rows(indices: np.ndarray) -> tuple[Row, ...]:
        return tuple(
            Row(
                q=ds.q_rad[idx].copy(),
                tcp=ds.nominal_tcp_m[idx].copy(),
                flange=ds.nominal_tcp_m[idx].copy(),
                mass=np.asarray(float(p_kg[idx]), dtype=np.float64) if use_load else None,
                com=p_com[idx].copy() if use_load else None,
            )
            for idx in indices
        )

    sup_rows = _make_rows(sup_idx)
    qry_rows = _make_rows(qry_idx)
    obs_list = tuple(Observation(position=obs_m[idx].copy(), orientation=None) for idx in sup_idx)

    qry_q = ds.q_rad[qry_idx]
    u_q, inv_idx = np.unique(qry_q, axis=0, return_inverse=True)

    req = UnifiedRequestV12(
        support_budget=len(sup_rows),
        view="pos3d" if (include_chain and use_load) else ("pos_only_no_load" if include_chain else "native_pos_only"),
        robot=robot,
        support=sup_rows,
        observations=obs_list,
        query=qry_rows,
        query_q=u_q,
        indices=inv_idx,
    )
    y_qry_mm = 1000.0 * (obs_m[qry_idx] - ds.nominal_tcp_m[qry_idx, :3, 3])
    return req, y_qry_mm


def build_real_request_6d(
    ds: RealRobotDatasetV12,
    sup_idx: np.ndarray,
    qry_idx: np.ndarray,
    *,
    include_chain: bool = True,
    include_load: bool = False,
    obs_pos_override_m: np.ndarray | None = None,
    obs_rot_override_mats: np.ndarray | None = None,
    payload_override_kg: np.ndarray | None = None,
    payload_com_override_m: np.ndarray | None = None,
) -> tuple[UnifiedRequestV12, np.ndarray]:
    """构建原生 6D（位置 + 姿态）UnifiedRequestV12 请求对象及查询集精确 6D 左坐标卡目标。"""
    if ds.obs_rot_mats is None and obs_rot_override_mats is None:
        raise ValueError(f"{ds.name} does not contain 6D orientation measurements")
    sup_idx = np.asarray(sup_idx, dtype=int)
    qry_idx = np.asarray(qry_idx, dtype=int)
    pos_arr = ds.obs_pos_m if obs_pos_override_m is None else obs_pos_override_m
    rot_arr = ds.obs_rot_mats if obs_rot_override_mats is None else obs_rot_override_mats
    pay_arr = ds.payload_kg if payload_override_kg is None else payload_override_kg
    com_arr = ds.payload_com_m if payload_com_override_m is None else payload_com_override_m
    use_load = bool(include_load and pay_arr is not None)

    if include_chain:
        robot = ds.robot
    else:
        pub_nc = dict(ds.robot_public)
        pub_nc["nominal_chain"] = {"value": None, "mask": False}
        pub_nc["link_mass_kg"] = {"value": None, "mask": False}
        pub_nc["link_com_body_m"] = {"value": None, "mask": False}
        robot = Robot.from_public(pub_nc)

    def _make_rows(indices: np.ndarray) -> tuple[Row, ...]:
        return tuple(
            Row(
                q=ds.q_rad[idx].copy(),
                tcp=ds.nominal_tcp_m[idx].copy(),
                flange=ds.nominal_tcp_m[idx].copy(),
                mass=float(pay_arr[idx]) if use_load else None,
                com=com_arr[idx].copy() if (use_load and com_arr is not None) else (np.zeros(3, dtype=np.float64) if use_load else None),
            )
            for idx in indices
        )

    sup_rows = _make_rows(sup_idx)
    qry_rows = _make_rows(qry_idx)
    obs_list = tuple(
        Observation(position=pos_arr[idx].copy(), orientation=rot_arr[idx].copy())
        for idx in sup_idx
    )
    qry_q = ds.q_rad[qry_idx]
    u_q, inv_idx = np.unique(qry_q, axis=0, return_inverse=True)
    if include_chain and use_load:
        view = "pose6d"
    elif include_chain:
        view = "no_load"
    elif use_load:
        view = "no_physical"
    else:
        view = "native"

    req = UnifiedRequestV12(
        support_budget=len(sup_rows),
        view=view,
        robot=robot,
        support=sup_rows,
        observations=obs_list,
        query=qry_rows,
        query_q=u_q,
        indices=inv_idx,
    )
    y_qry_6d = np.stack([
        chart_log(pose(pos_arr[idx], rot_arr[idx]) @ np.linalg.inv(ds.nominal_tcp_m[idx]))
        for idx in qry_idx
    ], axis=0)
    return req, y_qry_6d
