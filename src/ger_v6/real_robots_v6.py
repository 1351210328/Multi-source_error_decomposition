"""真实机器人激光跟踪仪计量数据加载器、官方名义运动学链与物理反事实注入工具。

支持 Ubuntu_4k 上归档的核心真实机器人数据集（首批 5 台共 8,943 条独立真实观测，以及扩展开源数据集）：
  1. KUKA KR300 R2500 ultra（外部开源 Recherche Data Gouv DOI: 10.57745/dwuc0h，API 3 激光跟踪仪）
     - subworkspace_1（3,300 行，负载 4 / 72 / 120 kg，569 组精确 ||dq||=0 同构型对比对）
     - subworkspace_2（3,300 行，负载 4 / 68 / 120 kg，623 组精确 ||dq||=0 同构型对比对）
  2. UR5（内部实测，727 行，经 Rz(pi) UR 基座约定对齐的精确 ur5.json 运动学链）
  3. KUKA KR210 R2700-2（内部实测，1,004 行，官方 ROS kr210_r2700_2_macro.xacro，正运动学残差 0.25 um）
  4. KUKA KR210 R3100（内部实测，跨 4 个独立测量批次共 271 行，官方 ROS xacro，正运动学残差 0.14 um）
  5. KUKA KR240 R3330（内部实测，共 341 行：训练集 273 + 测试集 68，官方 ROS xacro，正运动学残差 0.20 um）
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chain_frames, gravity_torques  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.models.ger_v0.public import Observation, Robot, Row  # noqa: E402

GRAVITY = np.array([0.0, 0.0, -9.80665], dtype=np.float64)


# 6 个运动连杆的标准质量占比分布（与 GER-v6 及工业 6R 机械臂一致）
_LINK_MASS_FRAC = np.array([0.22, 0.30, 0.22, 0.12, 0.08, 0.06], dtype=np.float64)


def _dh_std_mat(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """标准 DH 齐次变换矩阵：Rz(theta) Tz(d) Tx(a) Rx(alpha)。"""
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=np.float64)


def _std_dh_to_pre_post(
    std_dh: list[tuple[float, float, float, float]],
    base_tf: np.ndarray | None = None,
    tool_tf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将标准 DH 参数列表 (a, alpha, d, theta_offset) 转换为 (pre, post, axes, flange)。

    由于 T_i(q_i) = Rz(q_i) @ Rz(theta_off_i) @ Tz(d_i) @ Tx(a_i) @ Rx(alpha_i)，
    令 pre[i] = Rz(theta_off_i)（并将 base_tf 吸收进 pre[0]）、
    axes[i] = [0, 0, 1]、post[i] = Tz(d_i) @ Tx(a_i) @ Rx(alpha_i) 即可获得精确正运动学。
    """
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
    """刚体配准求解 R @ P[i] + t ~= Q[i]。"""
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
    """基于 Python 标准库零外部依赖读取 .xlsx 工作簿中 sheet1 的全部行。"""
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


def _chain_to_public_robot(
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

    # 在各连杆体坐标系下，将连杆质心近似置于指向下一关节的半跨度处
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


def _chain_fk_all(q_rad: np.ndarray, pre: np.ndarray, axes: np.ndarray, post: np.ndarray, flange: np.ndarray) -> np.ndarray:
    bodies, _, _ = chain_frames(q_rad, pre, axes, post)
    return bodies[:, -1] @ flange


def _compute_denom_nm(robot: Robot) -> float:
    """计算与 src/models/ger_phyj/basis.py 完全一致的柔顺度无量纲化分母（单位：N*m）。"""
    f = robot.features
    pre = f[:72].reshape(6, 3, 4)
    post = f[72:144].reshape(6, 3, 4)
    flange = f[162:174].reshape(3, 4)
    weights = f[202:208]
    reach = np.r_[np.linalg.norm(pre[:, :3, 3], axis=1), np.linalg.norm(flange[:3, 3])]
    reach[1:] += np.linalg.norm(post[:, :3, 3], axis=1)
    length = max(float(reach.sum()), 1e-6)
    return float(weights.sum()) * 9.81 * length


def _spatial_groups(q_rad: np.ndarray, tol_rad: float = 0.015) -> np.ndarray:
    """对邻近关节构型进行连通分量聚类（L_inf <= tol_rad），防止近邻数据泄漏。"""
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
class RealRobotDatasetV6:
    name: str
    display_name: str
    robot_public: dict
    robot: Robot
    q_rad: np.ndarray              # (N, 6)
    nominal_tcp_m: np.ndarray      # (N, 4, 4)
    obs_pos_m: np.ndarray          # (N, 3)
    payload_kg: np.ndarray | None  # (N,) 或 None
    payload_com_m: np.ndarray | None  # (N, 3) 或 None
    batch_id: np.ndarray           # (N,) 字符串/整型测量批次标签
    groups: np.ndarray             # (N,) 整型空间聚类簇 ID
    fk_residual_mm: float
    denom_nm: float
    iso_repeatability_mm: float
    literature_stiffness_range_nm_rad: tuple[float, float]
    obs_rot_mats: np.ndarray | None = None  # (N, 3, 3) 实测 TCP 旋转矩阵（6 自由度测量时提供）
    source_kind: str = "internal"           # 数据来源类型："internal"（内部实测）或 "open_source"（开源数据）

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


def _build_kr300_chain() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """经核验的精确 KUKA KR300 R2500 ultra 名义运动学链（Selingue et al., JIRS 2023）。

    改进型 DH（Modified DH）参数：
      J1: alpha=0,     a=0,      d=0.675, theta=-q1
      J2: alpha=-pi/2, a=0.35,   d=0,     theta=+q2
      J3: alpha=0,     a=1.15,   d=0,     theta=+q3 - pi/2
      J4: alpha=-pi/2, a=-0.041, d=1.00,  theta=-q4
      J5: alpha=+pi/2, a=0,      d=0,     theta=+q5
      J6: alpha=-pi/2, a=0,      d=0.240, theta=-q6 + pi
    法兰坐标系下的工具 TCP 偏置：(164.391, -43.986, 48.695) mm。
    """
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


def load_kr300_real(v8_real_root: Path, subworkspace: int = 1) -> RealRobotDatasetV6:
    """加载 KUKA KR300 R2500 ultra 多负载 API 3 激光跟踪仪实测数据集（SW1 或 SW2）。"""
    csv_path = v8_real_root / "registered/external/raw" / f"subworkspace_{subworkspace}.csv"
    rows = _parse_csv(csv_path)
    q_rad = np.array([[float(r[f"Theta_{i} (rad)"]) for i in range(1, 7)] for r in rows], dtype=np.float64)
    payload_kg = np.array([float(r["Payload (kg)"]) for r in rows], dtype=np.float64)
    obs_pos_m = np.array([[float(r["X (mm)"]), float(r["Y (mm)"]), float(r["Z (mm)"])] for r in rows], dtype=np.float64) / 1000.0
    # 工具质心位置近似取工具 TCP 安装坐标系原点
    payload_com_m = np.broadcast_to(np.array([0.164391, -0.043986, 0.048695], dtype=np.float64), (len(rows), 3)).copy()

    pre, post, axes, flange, limits = _build_kr300_chain()
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
    robot = Robot.from_public(robot_pub)
    nom_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
    # 直接原始偏差（真实机器人误差，无需 Kabsch 刚体拟合）
    raw_rms = float(np.sqrt(np.mean(np.sum((1000.0 * (obs_pos_m - nom_tcp[:, :3, 3])) ** 2, axis=-1))))
    groups = _spatial_groups(q_rad, tol_rad=0.015)
    batch_id = np.array([f"SW{subworkspace}_m{int(round(m))}" for m in payload_kg])

    return RealRobotDatasetV6(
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
        denom_nm=_compute_denom_nm(robot),
        iso_repeatability_mm=0.06,
        literature_stiffness_range_nm_rad=(2.0e5, 3.0e6),
        source_kind="open_source",
    )


def load_internal_real(v8_root: Path, code: str) -> RealRobotDatasetV6:
    """加载 4 台内部实测真实机器人之一：UR5、R2700、R3100、R3330。"""
    raw_dir = v8_root / "real/raw/internal"
    kuka_dir = v8_root / "real/registered/v001/kuka_nominal"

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
        ur5_meta = json.loads((v8_root / "generation/models/ur5.json").read_text(encoding="utf-8"))
        # 施加 Rz(pi) 基座坐标系旋转对齐，使名义运动学链与 UR PolyScope 控制器坐标系一致
        rz_pi = np.diag([-1.0, -1.0, 1.0, 1.0])
        root_m = rz_pi @ np.asarray(ur5_meta["root_body_to_base_matrix_m"], dtype=np.float64)
        pre = np.stack([np.asarray(jf["parent_to_joint_matrix_m"], dtype=np.float64) for jf in ur5_meta["joint_frames"]], axis=0)
        pre[0] = root_m @ pre[0]
        post = np.stack([np.linalg.inv(np.asarray(jf["child_to_joint_matrix_m"], dtype=np.float64)) for jf in ur5_meta["joint_frames"]], axis=0)
        axes = np.stack([np.asarray(jf["axis_in_joint_frame"], dtype=np.float64) for jf in ur5_meta["joint_frames"]], axis=0)
        flange = np.asarray(ur5_meta["last_body_to_tcp_matrix_m"], dtype=np.float64)
        limits = np.deg2rad(np.asarray(ur5_meta["joint_limits_deg"], dtype=np.float64))
        masses = np.asarray(ur5_meta["native_physics_link_masses_kg"], dtype=np.float64)[:6]
        robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(masses.sum()), payload_rating_kg=5.0, link_masses=masses)
        fk_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
        fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
        # 采用控制器直接上报的精确名义 TCP 位置与旋转向量姿态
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
        fk_flange = _chain_fk_all(q_rad, pre, axes, post, flange)
        if code == "R3330":
            # 严格仅从训练集划分的名义位姿估计法兰到 TCP 的常值工具偏置
            tr_mask = batch_id == "train"
            offset_m = np.einsum("nij,ni->nj", fk_flange[tr_mask, :3, :3], p_nom_m[tr_mask] - fk_flange[tr_mask, :3, 3]).mean(axis=0)
            flange = flange.copy()
            flange[:3, 3] = flange[:3, 3] + flange[:3, :3] @ offset_m
            fk_flange = _chain_fk_all(q_rad, pre, axes, post, flange)
        fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_flange[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
        robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=mass_kg, payload_rating_kg=rating_kg)
        nom_tcp = fk_flange.copy()
        nom_tcp[:, :3, 3] = p_nom_m

    robot = Robot.from_public(robot_pub)
    groups = _spatial_groups(q_rad, tol_rad=0.015)
    return RealRobotDatasetV6(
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
        denom_nm=_compute_denom_nm(robot),
        iso_repeatability_mm=iso_rep,
        literature_stiffness_range_nm_rad=stiff_rng,
    )


def build_real_request(
    ds: RealRobotDatasetV6,
    sup_idx: np.ndarray,
    qry_idx: np.ndarray,
    *,
    include_load: bool = True,
    include_chain: bool = True,
    obs_pos_override_m: np.ndarray | None = None,
    payload_override_kg: np.ndarray | None = None,
    payload_com_override_m: np.ndarray | None = None,
) -> tuple[UnifiedRequestV6, np.ndarray]:
    """构建仅含三维位置观测的 UnifiedRequestV6 请求对象及查询集三维位置误差目标（单位：mm）。"""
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
        out = []
        for idx in indices:
            out.append(Row(
                q=ds.q_rad[idx].copy(),
                tcp=ds.nominal_tcp_m[idx].copy(),
                flange=ds.nominal_tcp_m[idx].copy(),
                mass=np.asarray(float(p_kg[idx]), dtype=np.float64) if use_load else None,
                com=p_com[idx].copy() if use_load else None,
            ))
        return tuple(out)

    sup_rows = _make_rows(sup_idx)
    qry_rows = _make_rows(qry_idx)
    obs_list = tuple(Observation(position=obs_m[idx].copy(), orientation=None) for idx in sup_idx)

    qry_q = ds.q_rad[qry_idx]
    u_q, inv_idx = np.unique(qry_q, axis=0, return_inverse=True)

    req = UnifiedRequestV6(
        support_budget=len(sup_rows),
        view="no_orientation" if (include_chain and use_load) else ("pos_only_no_load" if include_chain else "native_pos_only"),
        robot=robot,
        support=sup_rows,
        observations=obs_list,
        query=qry_rows,
        query_q=u_q,
        indices=inv_idx,
    )
    y_qry_mm = 1000.0 * (obs_m[qry_idx] - ds.nominal_tcp_m[qry_idx, :3, 3])
    return req, y_qry_mm


def load_tsinghua_ur5(ext_open_root: Path) -> RealRobotDatasetV6:
    """加载清华大学开源 UR5 激光跟踪仪数据集（Yao et al., Applied Soft Computing 2026）。

    合并 1,000 个网格位姿与 20 个随机位姿（共 1,020 个）。官方 UR5 标准 DH 参数 + 31 mm 靶球（SMR）
    工具偏置相对于指令位姿 (x_t, y_t, z_t) 的正运动学核验均方根误差仅为 0.013 mm。
    """
    ur5_dh = [
        (0.0,      np.pi / 2.0, 0.089159, 0.0),
        (-0.425,   0.0,         0.0,      0.0),
        (-0.39225, 0.0,         0.0,      0.0),
        (0.0,      np.pi / 2.0, 0.10915,  0.0),
        (0.0,     -np.pi / 2.0, 0.09465,  0.0),
        (0.0,      0.0,         0.0823,   0.0),
    ]
    d = ext_open_root / "tsinghua_ur5"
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
    pre, post, axes, flange = _std_dh_to_pre_post(ur5_dh, tool_tf=tool_tf)
    limits = np.broadcast_to(np.array([-2.0 * np.pi, 2.0 * np.pi]), (6, 2)).copy()
    link_masses = np.array([3.7000, 8.3930, 2.2750, 1.2190, 1.2190, 0.1879], dtype=np.float64)
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(link_masses.sum()), payload_rating_kg=5.0, link_masses=link_masses)
    robot = Robot.from_public(robot_pub)
    fk_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
    fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
    nom_tcp = fk_tcp.copy()
    nom_tcp[:, :3, 3] = p_nom_m
    return RealRobotDatasetV6(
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
        groups=_spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=fk_err_mm,
        denom_nm=_compute_denom_nm(robot),
        iso_repeatability_mm=0.10,
        literature_stiffness_range_nm_rad=(5.0e3, 8.0e4),
        source_kind="open_source",
    )


def load_alvin_ur10(ext_open_root: Path) -> RealRobotDatasetV6:
    """加载外部开源 UR10 Leica T-MAC 数据集（Alvin8584，80 个位姿，正运动学误差 0.0015 mm）。"""
    ur10_dh = [
        (0.0,      np.pi / 2.0, 0.1273,   0.0),
        (-0.612,   0.0,         0.0,      0.0),
        (-0.5723,  0.0,         0.0,      0.0),
        (0.0,      np.pi / 2.0, 0.163941, 0.0),
        (0.0,     -np.pi / 2.0, 0.1157,   0.0),
        (0.0,      0.0,         0.0922,   0.0),
    ]
    rows = _read_xlsx_sheet1_rows(ext_open_root / "alvin_ur10" / "RobotCalibData.xlsx")
    arr = np.array([[float(x) for x in r[:16]] for r in rows[2:] if len(r) >= 16], dtype=np.float64)
    q_rad = arr[:, 1:7]
    p_obs_m = arr[:, 7:10] / 1000.0
    p_nom_m = arr[:, 10:13] / 1000.0
    tool_tf = np.eye(4, dtype=np.float64)
    tool_tf[:3, 3] = np.array([-0.122499, 0.0, 0.087003], dtype=np.float64)
    pre, post, axes, flange = _std_dh_to_pre_post(ur10_dh, tool_tf=tool_tf)
    limits = np.broadcast_to(np.array([-2.0 * np.pi, 2.0 * np.pi]), (6, 2)).copy()
    link_masses = np.array([7.1, 12.7, 4.27, 2.0, 2.0, 0.365], dtype=np.float64)
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(link_masses.sum()), payload_rating_kg=10.0, link_masses=link_masses)
    robot = Robot.from_public(robot_pub)
    fk_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
    fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - p_nom_m)) ** 2, axis=-1))))
    nom_tcp = fk_tcp.copy()
    nom_tcp[:, :3, 3] = p_nom_m
    return RealRobotDatasetV6(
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
        groups=_spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=fk_err_mm,
        denom_nm=_compute_denom_nm(robot),
        iso_repeatability_mm=0.10,
        literature_stiffness_range_nm_rad=(1.0e4, 1.5e5),
        source_kind="open_source",
    )


def load_abb_irb120(ext_open_root: Path) -> RealRobotDatasetV6:
    """加载 ABB IRB 120 开源数据集（Li et al., IEEE TNNLS 2022，1,042 个位姿）。"""
    abb_dh = [
        (0.0,   -np.pi / 2.0, 0.290,  0.0),
        (0.270,  0.0,         0.0,   -np.pi / 2.0),
        (0.070, -np.pi / 2.0, 0.0,    0.0),
        (0.0,    np.pi / 2.0, 0.302,  0.0),
        (0.0,   -np.pi / 2.0, 0.0,    0.0),
        (0.0,    0.0,         0.072,  0.0),
    ]
    rows = _read_xlsx_sheet1_rows(ext_open_root / "abb_irb120" / "RobotCali-new.xlsx")
    arr = np.array([[float(x) for x in r[:10]] for r in rows[1:] if len(r) >= 10], dtype=np.float64)
    p_obs_m = arr[:, :3] / 1000.0
    q_rad = np.deg2rad(arr[:, 3:9])
    pre, post, axes, flange = _std_dh_to_pre_post(abb_dh)
    limits = np.deg2rad(np.array([
        [-165.0, 165.0],
        [-110.0, 110.0],
        [-110.0, 70.0],
        [-160.0, 160.0],
        [-120.0, 120.0],
        [-400.0, 400.0],
    ], dtype=np.float64))
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=25.0, payload_rating_kg=3.0)
    robot = Robot.from_public(robot_pub)
    nom_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
    raw_rms = float(np.sqrt(np.mean(np.sum((1000.0 * (p_obs_m - nom_tcp[:, :3, 3])) ** 2, axis=-1))))
    return RealRobotDatasetV6(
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
        groups=_spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=raw_rms,
        denom_nm=_compute_denom_nm(robot),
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
            for x in row[:len(hdr)]:
                s = x.strip().replace(",", ".")
                try:
                    vals.append(float(s))
                except ValueError:
                    vals.append(np.nan)
            rows.append(vals)
    return hdr, np.asarray(rows, dtype=np.float64)


def load_ipa_ur10_6d(ext_open_root: Path, series: str = "Series_C") -> RealRobotDatasetV6:
    """加载 Fraunhofer IPA UR10 6 自由度 Leica T-MAC 数据集（Landgraf et al., IEEE CASE 2021）。

    严格仅使用专用的 `calibration_handeye.csv`（独立的 25-26 个手眼标定位姿，绝不触碰测试测量点）
    将激光跟踪仪坐标系刚体配准至机器人基座坐标系。
    返回完整 6D 实测位姿（obs_pos_m 与 obs_rot_mats），经核验正运动学残差为 0.099 mm / 0.011 deg。
    """
    ur10_dh = [
        (0.0,      np.pi / 2.0, 0.1273,   0.0),
        (-0.612,   0.0,         0.0,      0.0),
        (-0.5723,  0.0,         0.0,      0.0),
        (0.0,      np.pi / 2.0, 0.163941, 0.0),
        (0.0,     -np.pi / 2.0, 0.1157,   0.0),
        (0.0,      0.0,         0.0922,   0.0),
    ]
    fname_map = {
        "Series_B": "measurements_joint_configurations.csv",
        "Series_C": "measurements_random_poses.csv",
        "Series_D": "measurements_iso_cubes.csv",
    }
    sdir = ext_open_root / "ipa_ur10" / series
    tm_f_init = np.loadtxt(sdir / "Trafo_TM_F_init.txt", dtype=np.float64)
    f_tm_init = np.linalg.inv(tm_f_init)
    f_tm_m = f_tm_init.copy()
    f_tm_m[:3, 3] /= 1000.0
    rz_pi = np.diag([-1.0, -1.0, 1.0, 1.0])
    pre, post, axes, flange = _std_dh_to_pre_post(ur10_dh, base_tf=rz_pi, tool_tf=f_tm_m)
    limits = np.broadcast_to(np.array([-2.0 * np.pi, 2.0 * np.pi]), (6, 2)).copy()
    link_masses = np.array([7.1, 12.7, 4.27, 2.0, 2.0, 0.365], dtype=np.float64)
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=float(link_masses.sum()), payload_rating_kg=10.0, link_masses=link_masses)
    robot = Robot.from_public(robot_pub)

    # 1) 严格从独立的 calibration_handeye.csv 求解激光跟踪仪到机器人基座的刚体变换 T_R_LT
    # ROS flange 与 tool0 坐标系约定转换采用 Trafo_TM_F_init_calib.txt @ T_F_TM（Series_D 为单位阵，B/C 为 90 deg 旋转）
    cal_tf = np.loadtxt(sdir / "Trafo_TM_F_init_calib.txt", dtype=np.float64)
    m_tf_he = cal_tf @ f_tm_m
    he_hdr, he_arr = _read_ipa_semicolon_csv(sdir / "calibration_handeye.csv")
    he_idx = {c: i for i, c in enumerate(he_hdr)}
    # 机器人基座坐标系下的法兰位姿（单位：m）
    he_p_f = he_arr[:, [he_idx["flange_x"], he_idx["flange_y"], he_idx["flange_z"]]]
    he_q_f = he_arr[:, [he_idx["flange_qx"], he_idx["flange_qy"], he_idx["flange_qz"], he_idx["flange_qw"]]]
    he_R_f = Rotation.from_quat(he_q_f).as_matrix()
    # 机器人基座坐标系下的名义 T-MAC 位姿：T_R_TM = T_R_F @ (cal_tf @ T_F_TM)
    he_p_tm_nom = he_p_f + np.einsum("nij,j->ni", he_R_f, m_tf_he[:3, 3])
    he_R_tm_nom = np.einsum("nij,jk->nik", he_R_f, m_tf_he[:3, :3])
    # 激光跟踪仪坐标系下的实测 T-MAC 位姿（单位：m）
    he_p_lt = he_arr[:, [he_idx["measurement_x"], he_idx["measurement_y"], he_idx["measurement_z"]]] / 1000.0
    he_R_lt = Rotation.from_euler(
        "XYZ",
        he_arr[:, [he_idx["measurement_rx"], he_idx["measurement_ry"], he_idx["measurement_rz"]]],
        degrees=True,
    ).as_matrix()
    R_R_LT, t_R_LT = _kabsch_se3(he_p_lt, he_p_tm_nom)
    # 严格仅在手眼标定位姿上求解姿态坐标系约定的常值旋转偏置 R_off
    dR_he = np.einsum("ij,njk->nik", R_R_LT, he_R_lt)
    M_he = np.einsum("nji,njk->ik", dR_he, he_R_tm_nom)
    U_he, _, Vt_he = np.linalg.svd(M_he)
    R_off = U_he @ Vt_he
    if np.linalg.det(R_off) < 0:
        U_he[:, -1] *= -1.0
        R_off = U_he @ Vt_he

    # 2) 加载测量序列，并仅使用手眼标定外参将其变换至机器人基座坐标系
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

    fk_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
    fk_err_mm = float(np.sqrt(np.mean(np.sum((1000.0 * (fk_tcp[:, :3, 3] - goal_p_m)) ** 2, axis=-1))))

    meas_p_lt = arr[:, [idx["measurement_x"], idx["measurement_y"], idx["measurement_z"]]] / 1000.0
    meas_R_lt = Rotation.from_euler(
        "XYZ",
        arr[:, [idx["measurement_rx"], idx["measurement_ry"], idx["measurement_rz"]]],
        degrees=True,
    ).as_matrix()
    obs_pos_m = meas_p_lt @ R_R_LT.T + t_R_LT[None, :]
    obs_rot_mats = np.einsum("ij,njk,kl->nil", R_R_LT, meas_R_lt, R_off)

    return RealRobotDatasetV6(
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
        groups=_spatial_groups(q_rad, tol_rad=0.015),
        fk_residual_mm=fk_err_mm,
        denom_nm=_compute_denom_nm(robot),
        iso_repeatability_mm=0.10,
        literature_stiffness_range_nm_rad=(1.0e4, 1.5e5),
        source_kind="open_source",
    )


def build_real_request_6d(
    ds: RealRobotDatasetV6,
    sup_idx: np.ndarray,
    qry_idx: np.ndarray,
    *,
    include_chain: bool = True,
    include_load: bool = False,
    obs_pos_override_m: np.ndarray | None = None,
    obs_rot_override_mats: np.ndarray | None = None,
    payload_override_kg: np.ndarray | None = None,
    payload_com_override_m: np.ndarray | None = None,
) -> tuple[UnifiedRequestV6, np.ndarray]:
    """构建原生 6D（位置 + 姿态）UnifiedRequestV6 请求对象及查询集精确 6D 左坐标卡目标。

    目标向量 xi_true = [rho_mm(3), phi_rad(3)] 满足 T_meas = exp(xi) @ T_nom。
    """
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
        view = "full"
    elif include_chain:
        view = "no_load"
    elif use_load:
        view = "no_physical"
    else:
        view = "native"

    req = UnifiedRequestV6(
        support_budget=len(sup_rows),
        view=view,
        robot=robot,
        support=sup_rows,
        observations=obs_list,
        query=qry_rows,
        query_q=u_q,
        indices=inv_idx,
    )
    # 查询位姿的精确左坐标卡 SE(3) 误差 xi_true = (rho_mm, phi_rad)
    from src.models.ger_v0.public import chart_log, pose
    y_qry_6d = np.stack([
        chart_log(pose(pos_arr[idx], rot_arr[idx]) @ np.linalg.inv(ds.nominal_tcp_m[idx]))
        for idx in qry_idx
    ], axis=0)
    return req, y_qry_6d


def compute_self_gravity_torque_norm(ds: RealRobotDatasetV6) -> tuple[np.ndarray, np.ndarray]:
    """计算各关节构型下的名义自重重力矩向量（单位：N*m）及 J2-J3 关节力矩范数。"""
    f = ds.robot.features
    pre = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    flange = np.eye(4, dtype=np.float64)
    pre[:, :3, :] = f[:72].reshape(6, 3, 4)
    post[:, :3, :] = f[72:144].reshape(6, 3, 4)
    axes = f[144:162].reshape(6, 3)
    flange[:3, :] = f[162:174].reshape(3, 4)
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)

    bodies, directions, origins = chain_frames(ds.q_rad, pre, axes, post)
    tip = bodies[:, -1] @ flange
    zeros_m = np.zeros(len(ds.q_rad), dtype=np.float64)
    zeros_c = np.zeros((len(ds.q_rad), 3), dtype=np.float64)
    tau_self = gravity_torques(bodies, directions, origins, weights, centers, tip, zeros_m, zeros_c, GRAVITY)
    norm_j23 = np.linalg.norm(tau_self[:, 1:3], axis=-1)
    return tau_self, norm_j23


def inject_physical_counterfactual(
    ds: RealRobotDatasetV6,
    kind: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """在真实测量数据上注入精确已知的物理摄动反事实增量（实验 E-Real-4）。

    kind == 'G'：通过精确运动学链注入已知关节零位偏置（0.08-0.15 deg）与连杆平移公差 ->
                 返回 (obs_pos_inj_m, delta_pos_mm, None, None)。
    kind == 'E'：通过精确雅可比矩阵与文献关节刚度注入已知虚拟多负载弹性变形（0% / 40% / 80% 额定负载）->
                 返回 (obs_pos_inj_m, delta_pos_mm, load_kg, com_m)。
    """
    rng = np.random.default_rng(seed)
    f = ds.robot.features
    pre = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    flange = np.eye(4, dtype=np.float64)
    pre[:, :3, :] = f[:72].reshape(6, 3, 4)
    post[:, :3, :] = f[72:144].reshape(6, 3, 4)
    axes = f[144:162].reshape(6, 3)
    flange[:3, :] = f[162:174].reshape(3, 4)
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)
    rating = float(f[228])

    n = len(ds.q_rad)
    if kind == "G":
        # 精确 SE(3) 物理几何摄动：关节零位标定偏置 + 连杆位置公差
        dq0 = rng.uniform(0.08, 0.15, size=6) * rng.choice([-1.0, 1.0], size=6) * (np.pi / 180.0)
        dlink = rng.normal(0.0, 0.0004, size=(6, 3))  # 0.4 mm 连杆位置公差
        pre_pert = pre.copy()
        pre_pert[:, :3, 3] += dlink
        t_nom = _chain_fk_all(ds.q_rad, pre, axes, post, flange)
        t_pert = _chain_fk_all(ds.q_rad + dq0[None, :], pre_pert, axes, post, flange)
        delta_m = t_pert[:, :3, 3] - t_nom[:, :3, 3]
        return ds.obs_pos_m + delta_m, 1000.0 * delta_m, None, None

    if kind == "E":
        # 面向已知合成虚拟负载等级（0% / 40% / 80% 额定负载）的精确雅可比弹性变形
        levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
        mass_kg = rng.choice(levels, size=n)
        com_m = np.broadcast_to(np.array([0.0, 0.0, 0.10], dtype=np.float64), (n, 3)).copy()
        bodies, directions, origins = chain_frames(ds.q_rad, pre, axes, post)
        tip = bodies[:, -1] @ flange
        tau_m = gravity_torques(bodies, directions, origins, weights, centers, tip, mass_kg, com_m, GRAVITY)
        # 物理一致的关节柔顺度增量作用于总重力矩（自重 + 末端负载）
        k_lo, k_hi = ds.literature_stiffness_range_nm_rad
        # 缩放刚度增量，使注入的弹性变形均方根幅度约为 1-3 mm
        k_j = np.exp(rng.uniform(np.log(k_lo * 2.0), np.log(k_hi * 2.0), size=6))
        k_j[3:] *= 0.5
        dq_e = tau_m / k_j[None, :]  # (N, 6) rad
        # 通过精确 TCP 平动雅可比矩阵 J_v = cross(directions, tip - origins) 传播至末端位移
        jv = np.cross(directions, tip[:, None, :3, 3] - origins)  # (N, 6, 3) m/rad
        delta_m = np.einsum("nja,nj->na", jv, dq_e)
        return ds.obs_pos_m + delta_m, 1000.0 * delta_m, mass_kg, com_m

    raise ValueError(f"Unknown counterfactual kind: {kind}")


def inject_physical_counterfactual_6d(
    ds: RealRobotDatasetV6,
    kind: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """在 6D 真实测量数据上注入精确已知的 SE(3) 物理摄动（位置 + 姿态）。

    返回 (obs_pos_inj_m, obs_rot_inj_mats, delta_pos_mm, delta_rot_rad_vec, load_kg, com_m)。
    """
    if ds.obs_rot_mats is None:
        raise ValueError(f"{ds.name} does not have 6D orientation measurements")
    rng = np.random.default_rng(seed)
    f = ds.robot.features
    pre = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    post = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    flange = np.eye(4, dtype=np.float64)
    pre[:, :3, :] = f[:72].reshape(6, 3, 4)
    post[:, :3, :] = f[72:144].reshape(6, 3, 4)
    axes = f[144:162].reshape(6, 3)
    flange[:3, :] = f[162:174].reshape(3, 4)
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)
    rating = float(f[228])
    n = len(ds.q_rad)

    t_nom = _chain_fk_all(ds.q_rad, pre, axes, post, flange)
    if kind == "G":
        dq0 = rng.uniform(0.08, 0.15, size=6) * rng.choice([-1.0, 1.0], size=6) * (np.pi / 180.0)
        dlink = rng.normal(0.0, 0.0004, size=(6, 3))
        pre_pert = pre.copy()
        pre_pert[:, :3, 3] += dlink
        t_pert = _chain_fk_all(ds.q_rad + dq0[None, :], pre_pert, axes, post, flange)
        mass_kg, com_m = None, None
    elif kind == "E":
        levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
        mass_kg = rng.choice(levels, size=n)
        com_m = np.broadcast_to(np.array([0.0, 0.0, 0.10], dtype=np.float64), (n, 3)).copy()
        bodies, directions, origins = chain_frames(ds.q_rad, pre, axes, post)
        tip = bodies[:, -1] @ flange
        tau_m = gravity_torques(bodies, directions, origins, weights, centers, tip, mass_kg, com_m, GRAVITY)
        k_lo, k_hi = ds.literature_stiffness_range_nm_rad
        k_j = np.exp(rng.uniform(np.log(k_lo * 2.0), np.log(k_hi * 2.0), size=6))
        k_j[3:] *= 0.5
        dq_e = tau_m / k_j[None, :]
        t_pert = _chain_fk_all(ds.q_rad + dq_e, pre, axes, post, flange)
    else:
        raise ValueError(f"Unknown counterfactual kind: {kind}")

    delta_m = t_pert[:, :3, 3] - t_nom[:, :3, 3]
    # 左标架旋转摄动矩阵 dR = R_pert @ R_nom^T
    dR_left = np.einsum("nij,nkj->nik", t_pert[:, :3, :3], t_nom[:, :3, :3])
    rot_inj = np.einsum("nij,njk->nik", dR_left, ds.obs_rot_mats)
    drot_vec_rad = Rotation.from_matrix(dR_left).as_rotvec()
    return ds.obs_pos_m + delta_m, rot_inj, 1000.0 * delta_m, drot_vec_rad, mass_kg, com_m


def load_romano_kuka_multiload(
    ext_open_root: Path,
    xacro_path: Path,
    subset: str = "64pt_3load",
) -> RealRobotDatasetV6:
    """加载 UNIMORE 多负载 KUKA KR210 R2700 Prime FARO 激光跟踪仪数据集（Romano et al., RCIM 2026）。

    Mendeley Data DOI: 10.17632/6k37n6v5k5.1
    数据子集：
      - '64pt_3load'：1,152 行 = 64 个笛卡尔网格点 x 6 个逼近方向 x 3 档负载（39、79、105 kg）
      - '216pt_6dir_39kg'：1,296 行 = 216 个笛卡尔网格点 x 6 个逼近方向（39 kg 负载）
      - '100pt_lhs_39kg'：100 个拉丁超立方采样（LHS）随机评估位姿（39 kg 负载）
    基于官方 ROS kr210_r2700_2_macro.xacro 与指令 E6POS 姿态（A=0, B=90 deg, C=0）执行平滑单分支延拓逆运动学求解，
    实现约 8e-12 mm 的精确名义正运动学一致性。
    """
    from scipy.optimize import least_squares

    pre, post, axes, flange0, limits = _parse_kuka_xacro(xacro_path)
    flange = flange0.copy()
    flange[:3, 3] = flange0[:3, 3] + flange0[:3, :3] @ np.array([0.25, 0.0, 0.0], dtype=np.float64)
    R_goal = np.eye(3, dtype=np.float64)

    mroot = ext_open_root / "romano_kuka_multiload" / "01_Dataset"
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
            T = _chain_fk_all(q[None, :], pre, axes, post, flange)[0]
            dp = (T[:3, 3] - p_t) * 1000.0
            dR = Rotation.from_matrix(R_goal.T @ T[:3, :3]).as_rotvec() * 100.0
            return np.r_[dp, dR, 1e-4 * (q - q0)]

        sol = least_squares(_res_fn, q0, bounds=(b_lo, b_hi), ftol=1e-13, xtol=1e-13, gtol=1e-13)
        u_q[idx] = sol.x
        solved.append(int(idx))

    q_all = u_q[inv]
    nom_tcp = _chain_fk_all(q_all, pre, axes, post, flange)
    fk_err = float(np.sqrt(np.mean(np.sum((1000.0 * (nom_tcp[:, :3, 3] - cmd_m)) ** 2, axis=1))))
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1069.0, payload_rating_kg=210.0)
    robot = Robot.from_public(robot_pub)

    return RealRobotDatasetV6(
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
        groups=_spatial_groups(q_all, tol_rad=0.015),
        fk_residual_mm=fk_err,
        denom_nm=_compute_denom_nm(robot),
        iso_repeatability_mm=0.06,
        literature_stiffness_range_nm_rad=(1.0e6, 5.0e7),
        source_kind="open_source",
    )
