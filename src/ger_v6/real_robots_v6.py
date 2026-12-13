"""Real-World Robot Metrology Loaders, Official Nominal Kinematic Chains & Counterfactual Tools.

Supports all 5 real robots archived on Ubuntu_4k (8,943 unique real observations):
  1. KUKA KR300 R2500 ultra (External Recherche Data Gouv DOI: 10.57745/dwuc0h, API 3 Laser Tracker)
     - subworkspace_1 (3,300 rows, payloads 4 / 72 / 120 kg, 569 exact ||dq||=0 pairs)
     - subworkspace_2 (3,300 rows, payloads 4 / 68 / 120 kg, 623 exact ||dq||=0 pairs)
  2. UR5 (Internal, 727 rows, exact ur5.json chain aligned via Rz(pi) UR base convention)
  3. KUKA KR210 R2700-2 (Internal, 1,004 rows, official ROS kr210_r2700_2_macro.xacro, FK err 0.25 um)
  4. KUKA KR210 R3100 (Internal, 271 rows across 4 independent sessions, official ROS xacro, FK err 0.14 um)
  5. KUKA KR240 R3330 (Internal, 341 rows train 273 + test 68, official ROS xacro, FK err 0.20 um)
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


# Standard mass fraction distribution across 6 moving links (matches GER-v6 & industrial 6R arms)
_LINK_MASS_FRAC = np.array([0.22, 0.30, 0.22, 0.12, 0.08, 0.06], dtype=np.float64)


def _dh_std_mat(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Standard DH homogeneous transform: Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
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
    """Convert standard DH list (a, alpha, d, theta_offset) into (pre, post, axes, flange).

    Since T_i(q_i) = Rz(q_i) @ Rz(theta_off_i) @ Tz(d_i) @ Tx(a_i) @ Rx(alpha_i),
    setting pre[i] = Rz(theta_off_i) (with base_tf absorbed into pre[0]),
    axes[i] = [0, 0, 1], post[i] = Tz(d_i) @ Tx(a_i) @ Rx(alpha_i) gives EXACT FK!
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
    """Rigid alignment R @ P[i] + t ~= Q[i]."""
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
    """Zero-dependency stdlib reader for sheet1 of an .xlsx workbook."""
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
    """Build exact Robot.from_public schema dictionary from 6R kinematic chain."""
    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    axes = np.asarray(axes, dtype=np.float64)
    flange = np.asarray(flange, dtype=np.float64)
    limits_rad = np.asarray(limits_rad, dtype=np.float64)

    if link_masses is None:
        masses = np.maximum(float(total_mass_kg) * _LINK_MASS_FRAC, 0.5)
    else:
        masses = np.maximum(np.asarray(link_masses, dtype=np.float64), 0.1)

    # Approximate each link's CoM at half-span toward the next joint in its body frame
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
    """Exact compliance denominator (N*m) matching src/models/ger_phyj/basis.py."""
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
    """Cluster nearby joint configurations (L_inf <= tol_rad) to prevent near-neighbor leakage."""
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
    payload_kg: np.ndarray | None  # (N,) or None
    payload_com_m: np.ndarray | None  # (N, 3) or None
    batch_id: np.ndarray           # (N,) str/int session label
    groups: np.ndarray             # (N,) int spatial cluster ID
    fk_residual_mm: float
    denom_nm: float
    iso_repeatability_mm: float
    literature_stiffness_range_nm_rad: tuple[float, float]
    obs_rot_mats: np.ndarray | None = None  # (N, 3, 3) measured TCP rotation matrix if 6-DoF
    source_kind: str = "internal"           # "internal" or "open_source"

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
    """Parse official ROS kuka_experimental xacro into (pre, post, axes, flange, limits_rad)."""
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
    """Exact verified KUKA KR300 R2500 ultra nominal kinematic chain (Selingue et al., JIRS 2023).

    Modified DH:
      J1: alpha=0,     a=0,    d=0.675, theta=-q1
      J2: alpha=-pi/2, a=0.35, d=0,     theta=+q2
      J3: alpha=0,     a=1.15, d=0,     theta=+q3 - pi/2
      J4: alpha=-pi/2, a=-0.041, d=1.00, theta=-q4
      J5: alpha=+pi/2, a=0,    d=0,     theta=+q5
      J6: alpha=-pi/2, a=0,    d=0.240, theta=-q6 + pi
    Tool TCP offset in flange frame: (164.391, -43.986, 48.695) mm.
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
    """Load KUKA KR300 R2500 ultra multi-payload API 3 laser tracker dataset (SW1 or SW2)."""
    csv_path = v8_real_root / "registered/external/raw" / f"subworkspace_{subworkspace}.csv"
    rows = _parse_csv(csv_path)
    q_rad = np.array([[float(r[f"Theta_{i} (rad)"]) for i in range(1, 7)] for r in rows], dtype=np.float64)
    payload_kg = np.array([float(r["Payload (kg)"]) for r in rows], dtype=np.float64)
    obs_pos_m = np.array([[float(r["X (mm)"]), float(r["Y (mm)"]), float(r["Z (mm)"])] for r in rows], dtype=np.float64) / 1000.0
    # Tool CoM approximates the tool TCP mounting frame
    payload_com_m = np.broadcast_to(np.array([0.164391, -0.043986, 0.048695], dtype=np.float64), (len(rows), 3)).copy()

    pre, post, axes, flange, limits = _build_kr300_chain()
    robot_pub = _chain_to_public_robot(pre, post, axes, flange, limits, total_mass_kg=1120.0, payload_rating_kg=300.0)
    robot = Robot.from_public(robot_pub)
    nom_tcp = _chain_fk_all(q_rad, pre, axes, post, flange)
    # Direct raw discrepancy (real robot error, no Kabsch fitting needed)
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
    """Load one of the 4 internal real robots: UR5, R2700, R3100, R3330."""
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
        # Apply Rz(pi) base frame alignment so nominal chain matches UR PolyScope controller frame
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
        # Use exact controller-reported nominal TCP position & rotvec orientation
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
            # Estimate constant flange-to-TCP tool offset strictly from the train split nominal poses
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
    """Build a UnifiedRequestV6 (3D position-only observations) & query 3D error targets (mm)."""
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
    """Load Tsinghua external UR5 laser tracker dataset (Yao et al., Applied Soft Computing 2026).

    Combines 1,000 grid + 20 random poses (1,020 total). Official UR5 standard DH + 31 mm SMR tool offset
    verifies against commanded (x_t, y_t, z_t) with 0.013 mm RMS!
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
    """Load external UR10 Leica T-MAC dataset (Alvin8584, 80 poses, FK error 0.0015 mm)."""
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
    """Load ABB IRB 120 open dataset (Li et al., IEEE TNNLS 2022, 1,042 poses)."""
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
    """Load Fraunhofer IPA UR10 6-DoF Leica T-MAC dataset (Landgraf et al., IEEE CASE 2021).

    Strictly aligns Laser Tracker frame to Robot Base frame using ONLY the dedicated
    `calibration_handeye.csv` (independent 25-26 hand-eye poses, NEVER touching measurement queries!).
    Returns full 6D measured poses (obs_pos_m & obs_rot_mats) with verified 0.099 mm / 0.011 deg FK!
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

    # 1) Solve rigid LT -> Robot Base transform T_R_LT strictly from independent calibration_handeye.csv!
    # ROS flange vs tool0 convention uses Trafo_TM_F_init_calib.txt @ T_F_TM (identity for Series_D, 90-deg for B/C)
    cal_tf = np.loadtxt(sdir / "Trafo_TM_F_init_calib.txt", dtype=np.float64)
    m_tf_he = cal_tf @ f_tm_m
    he_hdr, he_arr = _read_ipa_semicolon_csv(sdir / "calibration_handeye.csv")
    he_idx = {c: i for i, c in enumerate(he_hdr)}
    # Flange pose in Robot base frame (m)
    he_p_f = he_arr[:, [he_idx["flange_x"], he_idx["flange_y"], he_idx["flange_z"]]]
    he_q_f = he_arr[:, [he_idx["flange_qx"], he_idx["flange_qy"], he_idx["flange_qz"], he_idx["flange_qw"]]]
    he_R_f = Rotation.from_quat(he_q_f).as_matrix()
    # Nominal T-MAC pose in Robot base frame: T_R_TM = T_R_F @ (cal_tf @ T_F_TM)
    he_p_tm_nom = he_p_f + np.einsum("nij,j->ni", he_R_f, m_tf_he[:3, 3])
    he_R_tm_nom = np.einsum("nij,jk->nik", he_R_f, m_tf_he[:3, :3])
    # Measured T-MAC pose in Laser Tracker frame (m)
    he_p_lt = he_arr[:, [he_idx["measurement_x"], he_idx["measurement_y"], he_idx["measurement_z"]]] / 1000.0
    he_R_lt = Rotation.from_euler(
        "XYZ",
        he_arr[:, [he_idx["measurement_rx"], he_idx["measurement_ry"], he_idx["measurement_rz"]]],
        degrees=True,
    ).as_matrix()
    R_R_LT, t_R_LT = _kabsch_se3(he_p_lt, he_p_tm_nom)
    # Solve constant orientation convention offset R_off strictly on handeye calibration poses
    dR_he = np.einsum("ij,njk->nik", R_R_LT, he_R_lt)
    M_he = np.einsum("nji,njk->ik", dR_he, he_R_tm_nom)
    U_he, _, Vt_he = np.linalg.svd(M_he)
    R_off = U_he @ Vt_he
    if np.linalg.det(R_off) < 0:
        U_he[:, -1] *= -1.0
        R_off = U_he @ Vt_he

    # 2) Load measurement series and transform into Robot Base frame using ONLY the handeye extrinsics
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
    """Build native 6D (position + orientation) UnifiedRequestV6 & exact 6D left-chart query targets.

    Target xi_true = [rho_mm(3), phi_rad(3)] satisfies T_meas = exp(xi) @ T_nom.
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
    # Exact left-chart SE(3) error xi_true = (rho_mm, phi_rad) for query poses
    from src.models.ger_v0.public import chart_log, pose
    y_qry_6d = np.stack([
        chart_log(pose(pos_arr[idx], rot_arr[idx]) @ np.linalg.inv(ds.nominal_tcp_m[idx]))
        for idx in qry_idx
    ], axis=0)
    return req, y_qry_6d


def compute_self_gravity_torque_norm(ds: RealRobotDatasetV6) -> tuple[np.ndarray, np.ndarray]:
    """Compute nominal self-weight gravity torque vector (N*m) & J2-J3 norm per configuration."""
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
    """Inject a known exact physical perturbation onto real measurements (E-Real-4).

    kind == 'G': injects known joint zero-offsets (0.08-0.15 deg) + link translation tolerances
                 via exact kinematic chain -> returns (obs_pos_inj_m, delta_pos_mm, None, None).
    kind == 'E': injects known virtual multi-payload elastic deflection (0% / 40% / 80% rated payload)
                 via exact Jacobian & literature stiffness -> returns (obs_pos_inj_m, delta_pos_mm, load_kg, com_m).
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
        # Exact SE(3) physical geometric perturbation: joint mastering offsets + link position tolerances
        dq0 = rng.uniform(0.08, 0.15, size=6) * rng.choice([-1.0, 1.0], size=6) * (np.pi / 180.0)
        dlink = rng.normal(0.0, 0.0004, size=(6, 3))  # 0.4 mm link tolerances
        pre_pert = pre.copy()
        pre_pert[:, :3, 3] += dlink
        t_nom = _chain_fk_all(ds.q_rad, pre, axes, post, flange)
        t_pert = _chain_fk_all(ds.q_rad + dq0[None, :], pre_pert, axes, post, flange)
        delta_m = t_pert[:, :3, 3] - t_nom[:, :3, 3]
        return ds.obs_pos_m + delta_m, 1000.0 * delta_m, None, None

    if kind == "E":
        # Exact Jacobian elastic deflection for synthetic known virtual payload levels (0 / 40 / 80% rated)
        levels = np.array([0.0, 0.4, 0.8], dtype=np.float64) * rating
        mass_kg = rng.choice(levels, size=n)
        com_m = np.broadcast_to(np.array([0.0, 0.0, 0.10], dtype=np.float64), (n, 3)).copy()
        bodies, directions, origins = chain_frames(ds.q_rad, pre, axes, post)
        tip = bodies[:, -1] @ flange
        tau_m = gravity_torques(bodies, directions, origins, weights, centers, tip, mass_kg, com_m, GRAVITY)
        # Physically consistent joint compliance increment acts on total gravity torque (self-weight + payload)
        k_lo, k_hi = ds.literature_stiffness_range_nm_rad
        # Scale stiffness increment so injected elastic deflection is ~1-3 mm RMS
        k_j = np.exp(rng.uniform(np.log(k_lo * 2.0), np.log(k_hi * 2.0), size=6))
        k_j[3:] *= 0.5
        dq_e = tau_m / k_j[None, :]  # (N, 6) rad
        # Propagate through exact TCP translational Jacobian J_v = cross(directions, tip - origins)
        jv = np.cross(directions, tip[:, None, :3, 3] - origins)  # (N, 6, 3) m/rad
        delta_m = np.einsum("nja,nj->na", jv, dq_e)
        return ds.obs_pos_m + delta_m, 1000.0 * delta_m, mass_kg, com_m

    raise ValueError(f"Unknown counterfactual kind: {kind}")


def inject_physical_counterfactual_6d(
    ds: RealRobotDatasetV6,
    kind: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Inject a known exact SE(3) physical perturbation (position + orientation) onto 6D real measurements.

    Returns (obs_pos_inj_m, obs_rot_inj_mats, delta_pos_mm, delta_rot_rad_vec, load_kg, com_m).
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
    # Left-frame rotation perturbation dR = R_pert @ R_nom^T
    dR_left = np.einsum("nij,nkj->nik", t_pert[:, :3, :3], t_nom[:, :3, :3])
    rot_inj = np.einsum("nij,njk->nik", dR_left, ds.obs_rot_mats)
    drot_vec_rad = Rotation.from_matrix(dR_left).as_rotvec()
    return ds.obs_pos_m + delta_m, rot_inj, 1000.0 * delta_m, drot_vec_rad, mass_kg, com_m


def load_romano_kuka_multiload(
    ext_open_root: Path,
    xacro_path: Path,
    subset: str = "64pt_3load",
) -> RealRobotDatasetV6:
    """Load UNIMORE Multi-Load KUKA KR210 R2700 Prime FARO Laser Tracker dataset (Romano et al., RCIM 2026).

    Mendeley Data DOI: 10.17632/6k37n6v5k5.1
    Subsets:
      - '64pt_3load': 1,152 rows = 64 Cartesian grid poses x 6 approach directions x 3 payloads (39, 79, 105 kg)
      - '216pt_6dir_39kg': 1,296 rows = 216 Cartesian grid poses x 6 approach directions at 39 kg
      - '100pt_lhs_39kg': 100 random LHS evaluation poses at 39 kg
    Uses smooth single-branch continuation IK on official ROS kr210_r2700_2_macro.xacro at commanded
    E6POS orientation (A=0, B=90 deg, C=0), achieving ~8e-12 mm exact nominal FK consistency.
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
