"""V10 层 2 零学习参数解析物理引擎（物理正向算子 / 标尺构造层）。

严格落实 `V10/docs/03_模型输入输出与物理信息隔离设计规范.md` 第三章：
1. 全模块零可学习参数、零虚拟训练集先验锚点，纯由经典刚体运动学、旋量理论与三维静力学解析推导；
2. 构造四组确定性物理正向算子（物理标尺）：
   - 刚体几何切空间正向算子 Phi_G(q) [N, 6, 42]；
   - 静力弹性柔顺正向算子 Phi_E(q, w) [N, 6, d_E]（支持 d_E=6 主轴柔顺与 d_E=18 主轴+双正交轴承离轴倾覆）；
   - 关节-末端伴随传递算子 A_adj(q) = M_chart(q) J_tcp(q) [N, 6, 6]；
   - 观测子空间投影算子 H_i（6D 为 I_6，3D 单靶球为 [I_3, -1000 * skew(p_nom)]）及实测误差向量 y_i。
3. 物理信息隔离声明：机械臂静态物理档案（Robot.features、绝对连杆尺寸/质量、额定负载）在本层
   完成算子构造后即止步，严禁挂载于返回的 `PhysicsOperatorsV10` 或向下游可学习神经网络暴露。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(PROJECT_ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_log, pose, skew  # noqa: E402
from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map  # noqa: E402
from src.models.ger_neural.graph import chain as unpack_chain  # noqa: E402
from src.models.phynet_v9.physics_features_v9 import (  # noqa: E402
    EXTRINSIC_G_INDICES,
    GEOMETRY_DIM,
    INTRINSIC_G_INDICES,
    _local_ortho_axes,
    _moments_3d_world,
    _rigid_bg_and_screws3d,
)
from V10.src.io.contracts import ValidatedRequestV10  # noqa: E402

# 左坐标卡 [mm(3), rad(3)] 的同量级 [mm, mrad] 均衡度量权重
METRIC_WEIGHTS_6D: np.ndarray = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)
# 刚体标尺双段切分阈值：良态主刚体子空间（条件数 <= 50，严格零阻尼以保约束二）与数值非零秩阈值
RIGID_WELL_COND_REL_TOL: float = 2e-2
RIGID_VALID_REL_TOL: float = 1e-8
# 奇对称空程物理基 tanh(tau_tilde / beta) 的无量纲过零过渡宽度
ODD_BACKLASH_BETA_V10: float = 0.05


@dataclass(frozen=True)
class PhysicsOperatorsV10:
    """层 2 零参数解析物理引擎输出容器（严禁挂载 Robot.features 或任何静态机型先验）。"""

    canonical_view: str            # 'full' 或 'missing_obs'
    support_budget: int            # 支持集条数 b
    d_g: int                       # 刚体几何算子维度（固定 42）
    d_e: int                       # 静力柔顺算子维度（6 或 18）
    has_obs_rot: bool              # 支持集是否含实测 3D 姿态
    all_obs_6d: bool               # 支持集是否全部为 6D 完整位姿观测
    all_obs_3d: bool               # 支持集是否全部为 3D 单靶球位置观测
    has_obs_q: bool                # 支持集是否含可选实测关节角

    # 支持集与查询集构型与位姿几何信息（用于空间相对几何与径向/切向分解）
    q_sup: np.ndarray              # (b, 6) 名义指令关节角 (rad)
    q_qry: np.ndarray              # (M_cond, 6) 查询名义指令关节角 (rad)
    query_q: np.ndarray            # (M_cfg, 6) 查询唯一关节构型 (rad)
    query_indices: np.ndarray      # (M_cond,) int
    joint_limits_rad: np.ndarray | None  # (6, 2) 仅用于归一化相对行程 u in [0, 1]^6
    p_nom_sup_m: np.ndarray        # (b, 3) 支持集名义 TCP 位置 (m)
    p_nom_qry_m: np.ndarray        # (M_cond, 3) 查询集名义 TCP 位置 (m)
    mass_sup_kg: np.ndarray        # (b,) 仅用于计算变载相对激励指标，严禁直接喂入网络

    # 四组核心物理正向算子（物理标尺）
    Phi_G_sup: np.ndarray          # (b, 6, 42)
    Phi_G_qry: np.ndarray          # (M_cond, 6, 42)
    Phi_E_sup: np.ndarray          # (b, 6, d_E)
    Phi_E_qry: np.ndarray          # (M_cond, 6, d_E)
    Phi_E_odd_sup: np.ndarray      # (b, 6, 6) 共享奇对称空程物理基（严格归属 E，被动非负锥）
    Phi_E_odd_qry: np.ndarray      # (M_cond, 6, 6) 查询集奇对称空程物理基
    A_adj_sup: np.ndarray          # (b, 6, 6) = M_chart(q) @ J_tcp(q)
    A_adj_qry: np.ndarray          # (M_cond, 6, 6)
    tau_3d_sup_scaled: np.ndarray  # (b, 6, 3) 经链特征力矩缩放后的三维静重力矩
    tau_3d_qry_scaled: np.ndarray  # (M_cond, 6, 3)

    # 观测投影算子与支持集实测误差向量（同时提供逐条变长堆叠形式与等宽稠密形式）
    obs_rot_mask: np.ndarray       # (b,) bool
    obs_dims: np.ndarray           # (b,) int，每条记录观测维数（3 或 6）
    row_slices: tuple[tuple[int, int], ...]  # 每条支持记录在堆叠观测向量中的起止切片
    y_obs_stacked: np.ndarray      # (N_obs,) 堆叠观测误差向量
    D_metric_stacked: np.ndarray   # (N_obs,) 与 y_obs_stacked 对齐的均衡度量权重
    X_G_stacked: np.ndarray        # (N_obs, 42) = H_S @ Phi_G_sup
    X_E_stacked: np.ndarray        # (N_obs, d_E) = H_S @ Phi_E_sup
    X_E_odd_stacked: np.ndarray    # (N_obs, 6) = H_S @ Phi_E_odd_sup
    X_adj_stacked: np.ndarray      # (N_obs, 6) = H_S @ A_adj_sup
    H_obs_blocks: tuple[np.ndarray, ...]     # 每条记录对应的 H_i [k_i, 6]

    # 当全 6D 或全 3D 时提供零循环稠密视图（混合时为 None）
    y_obs_dense: np.ndarray | None # (b, 6) 或 (b, 3)
    H_obs_dense: np.ndarray | None # (b, 6, 6) 或 (b, 3, 6)

    # 可选实测关节角跟踪偏差 dq_enc = q_obs - q_cmd（缺失时为 None）
    dq_enc_sup: np.ndarray | None  # (b, 6) 或 None


def pos_obs_jacobian_np(p_nom_m: np.ndarray) -> np.ndarray:
    """计算从左坐标卡 6D 旋量 [rho_mm, phi_rad] 到 3D TCP 位置位移 (mm) 的精确一阶观测投影矩阵 H [N, 3, 6]。"""
    p_nom_m = np.asarray(p_nom_m, dtype=np.float64)
    n = len(p_nom_m)
    H = np.zeros((n, 3, 6), dtype=np.float64)
    H[:, :, :3] = np.eye(3, dtype=np.float64)[None, :, :]
    H[:, :, 3:] = -1000.0 * skew(p_nom_m)
    return H


def left_chart_to_tcp_centered_np(xi_left: np.ndarray, p_nom_m: np.ndarray) -> np.ndarray:
    """在局部切空间一阶近似下，将左坐标卡 6D 旋量 [rho_mm, phi_rad] 线性双射至 TCP 中心坐标 [dp_tcp_mm, phi_rad]。

    注：该变换作为切空间内六维向量双射严格可逆，但对有限旋转 phi 仅是真实位移
    Delta p = J_l(phi) rho + 1000 * (Exp(phi) - I) p_nom 的一阶线性化（最终评测端使用精确非线性 chart_exp）。
    """
    xi = np.asarray(xi_left, dtype=np.float64)
    p = np.asarray(p_nom_m, dtype=np.float64)
    dp_tcp = xi[..., :3] - 1000.0 * np.cross(p, xi[..., 3:])
    return np.concatenate((dp_tcp, xi[..., 3:]), axis=-1)


def tcp_centered_to_left_chart_np(xi_tcp: np.ndarray, p_nom_m: np.ndarray) -> np.ndarray:
    """在局部切空间一阶近似下，将 TCP 中心坐标 [dp_tcp_mm, phi_rad] 经精确线性逆双射还原回左坐标卡 [rho_mm, phi_rad]。"""
    xi = np.asarray(xi_tcp, dtype=np.float64)
    p = np.asarray(p_nom_m, dtype=np.float64)
    rho = xi[..., :3] + 1000.0 * np.cross(p, xi[..., 3:])
    return np.concatenate((rho, xi[..., 3:]), axis=-1)


def split_rigid_subspace_v10(
    xg_w: np.ndarray,
    *,
    well_cond_rel_tol: float = RIGID_WELL_COND_REL_TOL,
    valid_rel_tol: float = RIGID_VALID_REL_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """将度量加权刚体标尺 xg_w 按条件数与最小残差自由度切分为良态主刚体与病态尾部。

    返回 (u_g, s_g, vt_g, well_rank, valid_rank)：
    - Zone 1 [0 : well_rank]：良态主刚体子空间（s_k >= well_cond_rel_tol * s_0，且至少保留 50% 标量自由度
      给 E/R/噪声），所有模型在此子空间严格保持零阻尼 / 平坦先验，确保约束二精确刚体平移等变；
    - Zone 2 [well_rank : valid_rank]：病态或低预算欠定刚体尾部（如 b=8/16 或奇异构型），
      允许模型施加尺度不变的相对谱阻尼 lambda_G 抑制小样本噪声放大。
    """
    xg_w = np.asarray(xg_w, dtype=np.float64)
    n_obs = xg_w.shape[0]
    u_g, s_g, vt_g = np.linalg.svd(xg_w, full_matrices=False)
    if len(s_g) == 0 or float(s_g[0]) <= 1e-12:
        return u_g, s_g, vt_g, 0, 0
    s_g0 = float(s_g[0])
    valid_rank = int(np.sum(s_g > (valid_rel_tol * s_g0)))
    cond_rank = int(np.sum(s_g >= (well_cond_rel_tol * s_g0)))
    # 在低预算（如 b=8/16 的 3D 场景）至少为弹性 E、残差 R 与噪声保留 50%（且 >= 12）的观测自由度
    max_well_rank = max(0, n_obs - max(12, n_obs // 2)) if n_obs <= 2 * valid_rank else valid_rank
    well_rank = min(valid_rank, cond_rank, max_well_rank)
    return u_g, s_g, vt_g, well_rank, valid_rank


def _assemble_phi_e(s_3d: np.ndarray, tau_3d: np.ndarray, include_offaxis_18: bool) -> np.ndarray:
    """将三维空间运动螺旋 S_3d [N, 6, 6, 3] 与三维静重力矩 tau_3d [N, 6, 3] 耦合为静力柔顺正向算子 Phi_E。"""
    if not include_offaxis_18:
        # 6 维主轴驱动柔顺基：[N, 6(李代数), 6(关节)]
        return s_3d[:, :, :, 0] * tau_3d[:, None, :, 0]
    # 18 维完整柔顺基：6 主轴 + 12 离轴倾覆，展平顺序为 [joint, axis(drive, ortho1, ortho2)]
    phi_18 = s_3d * tau_3d[:, None, :, :]  # [N, 6, 6, 3]
    return phi_18.reshape(len(s_3d), 6, 18)


def build_physics_operators_v10(
    vreq: ValidatedRequestV10,
    *,
    include_offaxis_18: bool = False,
) -> PhysicsOperatorsV10:
    """运行层 2 零参数解析物理引擎，将经校验的外部请求转化为物理正向算子与实测误差向量。"""
    f = np.asarray(vreq.robot.features, dtype=np.float64)
    spec = unpack_chain(vreq.robot)
    if spec is None:
        raise ValueError("无法从已校验 Robot 解包名义运动学链")

    pre = spec["joint_pre_m"]
    post = spec["joint_post_m"]
    axes = spec["joint_axis_local"]
    flange = spec["link6_to_flange_m"]
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)
    ortho_local = _local_ortho_axes(axes)
    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}

    b = vreq.support_budget
    m_cond = len(vreq.q_qry)
    q_all = np.vstack((vreq.q_sup, vreq.q_qry))
    mass_all = np.concatenate((vreq.mass_sup, vreq.mass_qry), axis=0)
    com_all = np.vstack((vreq.com_sup, vreq.com_qry))

    # 在唯一关节构型上一次性计算刚体基、三维运动螺旋与末端伴随映射，避免重复正运动学计算
    u_q, inv_all = np.unique(q_all, axis=0, return_inverse=True)
    bg_u, s3d_u, dirs_u, bod_u, ori_u, tip_u, arm_length = _rigid_bg_and_screws3d(
        u_q, pre, post, axes, ortho_local, flange
    )
    _, j_tcp_u, m_map_u = tcp_jacobian_and_chart_map(chain_dict, u_q)
    a_adj_u = np.einsum("uij,ujk->uik", m_map_u, j_tcp_u)  # (U_all, 6, 6) [mm/rad, rad/rad]

    denom_nm = max(float(weights.sum()) * 9.81 * arm_length, 1e-6)
    m3_all = _moments_3d_world(
        bod_u[inv_all], ori_u[inv_all], tip_u[inv_all], weights, centers, mass_all, com_all
    )
    tau_3d_all = np.einsum("njma,nja->njm", dirs_u[inv_all], m3_all) / denom_nm  # (b+M, 6, 3)

    phi_g_all = bg_u[inv_all]
    s3d_all = s3d_u[inv_all]
    a_adj_all = a_adj_u[inv_all]
    phi_e_all = _assemble_phi_e(s3d_all, tau_3d_all, include_offaxis_18=include_offaxis_18)
    d_e = phi_e_all.shape[-1]

    Phi_G_sup, Phi_G_qry = phi_g_all[:b], phi_g_all[b:]
    Phi_E_sup, Phi_E_qry = phi_e_all[:b], phi_e_all[b:]
    A_adj_sup, A_adj_qry = a_adj_all[:b], a_adj_all[b:]
    tau_3d_sup, tau_3d_qry = tau_3d_all[:b], tau_3d_all[b:]

    # 共享 6 维奇对称空程物理基 Phi_E_odd(q, w) = 1e-3 * A_adj(q) @ diag(tanh(tau_tilde_drive / beta))
    # 乘以 1e-3 对齐至 [mm/mrad, rad/mrad]（与 Phi_E 同量纲），仅以支持集峰值归一化力矩以保 0-齐次尺度不变
    tau_peak_sup = max(float(np.max(np.linalg.norm(tau_3d_sup, axis=-1))), 1e-12)
    tanh_drv_sup = np.tanh(np.clip(tau_3d_sup[:, :, 0] / tau_peak_sup, -1.0, 1.0) / ODD_BACKLASH_BETA_V10)
    tanh_drv_qry = np.tanh((tau_3d_qry[:, :, 0] / tau_peak_sup) / ODD_BACKLASH_BETA_V10)
    Phi_E_odd_sup = (1e-3 * A_adj_sup) * tanh_drv_sup[:, None, :]  # (b, 6, 6) [mm/mrad, rad/mrad]
    Phi_E_odd_qry = (1e-3 * A_adj_qry) * tanh_drv_qry[:, None, :]  # (M_cond, 6, 6) [mm/mrad, rad/mrad]

    # 构造支持集实测误差向量 y_i 与观测投影矩阵 H_i
    p_nom_sup_m = vreq.tcp_sup[:, :3, 3]
    p_nom_qry_m = vreq.tcp_qry[:, :3, 3]
    H_pos_all = pos_obs_jacobian_np(p_nom_sup_m)
    eye6 = np.eye(6, dtype=np.float64)
    metric_3 = np.ones(3, dtype=np.float64)

    y_list: list[np.ndarray] = []
    d_list: list[np.ndarray] = []
    H_blocks: list[np.ndarray] = []
    xg_list: list[np.ndarray] = []
    xe_list: list[np.ndarray] = []
    xe_odd_list: list[np.ndarray] = []
    xa_list: list[np.ndarray] = []
    row_slices: list[tuple[int, int]] = []
    obs_dims = np.empty((b,), dtype=int)

    cursor = 0
    for i in range(b):
        if vreq.obs_rot_mask[i]:
            assert vreq.obs_rot_sup is not None
            t_obs_i = pose(vreq.obs_pos_sup[i], vreq.obs_rot_sup[i])
            y_i = chart_log(t_obs_i @ np.linalg.inv(vreq.tcp_sup[i]))
            H_i = eye6
            w_i = METRIC_WEIGHTS_6D
            k_i = 6
        else:
            y_i = 1000.0 * (vreq.obs_pos_sup[i] - p_nom_sup_m[i])
            H_i = H_pos_all[i]
            w_i = metric_3
            k_i = 3
        y_list.append(y_i)
        d_list.append(w_i)
        H_blocks.append(H_i)
        xg_list.append(H_i @ Phi_G_sup[i])
        xe_list.append(H_i @ Phi_E_sup[i])
        xe_odd_list.append(H_i @ Phi_E_odd_sup[i])
        xa_list.append(H_i @ A_adj_sup[i])
        row_slices.append((cursor, cursor + k_i))
        obs_dims[i] = k_i
        cursor += k_i

    all_obs_6d = bool(vreq.obs_rot_mask.all())
    all_obs_3d = bool((~vreq.obs_rot_mask).all())
    y_obs_dense = np.stack(y_list, axis=0) if (all_obs_6d or all_obs_3d) else None
    H_obs_dense = np.stack(H_blocks, axis=0) if (all_obs_6d or all_obs_3d) else None

    dq_enc_sup = (vreq.obs_q_sup - vreq.q_sup) if vreq.obs_q_sup is not None else None
    limits = np.asarray(vreq.robot.limits, dtype=np.float64).copy() if vreq.robot.limits is not None else None

    return PhysicsOperatorsV10(
        canonical_view=vreq.canonical_view,
        support_budget=b,
        d_g=GEOMETRY_DIM,
        d_e=d_e,
        has_obs_rot=vreq.has_obs_rot,
        all_obs_6d=all_obs_6d,
        all_obs_3d=all_obs_3d,
        has_obs_q=vreq.has_obs_q,
        q_sup=vreq.q_sup,
        q_qry=vreq.q_qry,
        query_q=vreq.query_q,
        query_indices=vreq.query_indices,
        joint_limits_rad=limits,
        p_nom_sup_m=p_nom_sup_m,
        p_nom_qry_m=p_nom_qry_m,
        mass_sup_kg=vreq.mass_sup,
        Phi_G_sup=Phi_G_sup,
        Phi_G_qry=Phi_G_qry,
        Phi_E_sup=Phi_E_sup,
        Phi_E_qry=Phi_E_qry,
        Phi_E_odd_sup=Phi_E_odd_sup,
        Phi_E_odd_qry=Phi_E_odd_qry,
        A_adj_sup=A_adj_sup,
        A_adj_qry=A_adj_qry,
        tau_3d_sup_scaled=tau_3d_sup,
        tau_3d_qry_scaled=tau_3d_qry,
        obs_rot_mask=vreq.obs_rot_mask,
        obs_dims=obs_dims,
        row_slices=tuple(row_slices),
        y_obs_stacked=np.concatenate(y_list, axis=0),
        D_metric_stacked=np.concatenate(d_list, axis=0),
        X_G_stacked=np.vstack(xg_list),
        X_E_stacked=np.vstack(xe_list),
        X_E_odd_stacked=np.vstack(xe_odd_list),
        X_adj_stacked=np.vstack(xa_list),
        H_obs_blocks=tuple(H_blocks),
        y_obs_dense=y_obs_dense,
        H_obs_dense=H_obs_dense,
        dq_enc_sup=dq_enc_sup,
    )


__all__ = [
    "EXTRINSIC_G_INDICES",
    "GEOMETRY_DIM",
    "INTRINSIC_G_INDICES",
    "METRIC_WEIGHTS_6D",
    "ODD_BACKLASH_BETA_V10",
    "PhysicsOperatorsV10",
    "RIGID_VALID_REL_TOL",
    "RIGID_WELL_COND_REL_TOL",
    "build_physics_operators_v10",
    "left_chart_to_tcp_centered_np",
    "pos_obs_jacobian_np",
    "split_rigid_subspace_v10",
    "tcp_centered_to_left_chart_np",
]
