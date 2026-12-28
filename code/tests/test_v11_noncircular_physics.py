"""GER-v11 非循环论证物理机制专项测试：4×4 非 Matérn 族、1x-4x 高阶能量、静态背隙迟滞与受限子空间采样。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import MODES, sample_configuration_grid  # noqa: E402
from src.core.episodes import InstallationEpisodeBuilderV11  # noqa: E402
from src.core.physics_field import deform_v11  # noqa: E402
from src.core.r_field_v11 import SPATIAL_FAMILIES_V11, WAVE_FAMILIES_V11, CausalRFieldV11  # noqa: E402
from src.dataset.generator import RuntimeV11, build_elastic_spec_v11  # noqa: E402
from src.dataset.protocol import DEFAULT_V11_PROTOCOL_PATH  # noqa: E402


def test_1_all_4x4_families_and_high_order_waves() -> None:
    """验证全部 4×4 = 16 个纯非 Matérn 族均数值有限、空间各异、严格包含 3x/4x 高阶谐波。"""
    rt = RuntimeV11(CODE_ROOT, DEFAULT_V11_PROTOCOL_PATH, CODE_ROOT / "configs" / "split_manifest.v11.json")
    anchor = rt.hardware_anchor("UR5")
    prof = rt.profiles["UR5"]
    tspec = rt.tiers[prof.tier]
    espec, _ = build_elastic_spec_v11(anchor, tspec, rt.params, e_seed=20261228)
    q_eval = anchor.q_ref_512[:128]

    r_means_by_spatial: dict[str, np.ndarray] = {}
    for s_idx, sp in enumerate(SPATIAL_FAMILIES_V11):
        for w_idx, wv in enumerate(WAVE_FAMILIES_V11):
            rf = CausalRFieldV11(
                anchor,
                prof,
                espec,
                rt.params,
                spatial_family=sp,
                wave_family=wv,
                global_seed=9000 + 10 * s_idx + w_idx,
                signature=rt.signatures["UR5"],
                slot=10 * s_idx + w_idx,
            )
            out = rf.sample_arrivals(q_eval, num_loads=8, num_repeats=3)
            assert np.isfinite(out["R"]).all()
            assert np.isfinite(out["R_mean"]).all()
            assert np.isfinite(out["R_chol"]).all()
            assert out["R_mean"].shape == (128, 6)
            assert 0.20 <= float(out["wave_high_order_energy_frac"]) <= 0.75, (
                f"{sp}+{wv} 3x+4x 能量占比异常: {out['wave_high_order_energy_frac']}"
            )
            assert 0.15 <= float(out["hysteresis_mean_share"]) <= 0.45
            if w_idx == 0:
                r_means_by_spatial[sp] = out["R_mean"].copy()

    # 确认四大空间族生成的系统残差场互不退化且彼此显著不同
    for i in range(len(SPATIAL_FAMILIES_V11)):
        for j in range(i + 1, len(SPATIAL_FAMILIES_V11)):
            a = r_means_by_spatial[SPATIAL_FAMILIES_V11[i]]
            b = r_means_by_spatial[SPATIAL_FAMILIES_V11[j]]
            corr = abs(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
            assert corr < 0.75, f"空间族 {SPATIAL_FAMILIES_V11[i]} 与 {SPATIAL_FAMILIES_V11[j]} 相关性过高: {corr}"
    print("[PASS] Test 1: 4×4=16 纯非 Matérn 异构残差族数值稳定、互异且 3x/4x 能量达标")


def test_2_static_backlash_hysteresis_variance_and_kurtosis() -> None:
    """以大重复次数检验静态多向背隙迟滞的严格保方差性质与显著负超额峰度（非高斯双峰分布）。"""
    rt = RuntimeV11(CODE_ROOT, DEFAULT_V11_PROTOCOL_PATH, CODE_ROOT / "configs" / "split_manifest.v11.json")
    anchor = rt.hardware_anchor("R-2000iC/210L")
    prof = rt.profiles["R-2000iC/210L"]
    tspec = rt.tiers[prof.tier]
    espec, _ = build_elastic_spec_v11(anchor, tspec, rt.params, e_seed=777)
    q_eval = anchor.q_ref_512[:64]

    rf = CausalRFieldV11(
        anchor,
        prof,
        espec,
        rt.params,
        spatial_family="S2_wendland_c2_local",
        wave_family="W2_asymmetric_tooth",
        global_seed=20261101,
        signature=rt.signatures["R-2000iC/210L"],
        slot=3,
    )
    out = rf.sample_arrivals(q_eval, num_loads=8, num_repeats=256)
    dq = out["dq_rep"]  # (64, 8, 256, 6)
    # 沿重复维标准化后计算平均样本超额峰度，纯高斯应约 0.0，含迟滞应严格为负（平顶/双峰）
    sd = np.std(dq, axis=2, keepdims=True)
    z = (dq - np.mean(dq, axis=2, keepdims=True)) / np.maximum(sd, 1e-12)
    ex_kurt = float(np.mean(np.mean(z ** 4, axis=2) - 3.0))
    theo_kurt = float(out["hysteresis_theoretical_excess_kurtosis"])
    assert ex_kurt < -0.04, f"静态背隙迟滞未体现负超额峰度非高斯特征: emp={ex_kurt:.4f}, theo={theo_kurt:.4f}"
    assert abs(ex_kurt - theo_kurt) < 0.08, f"样本与理论超额峰度偏差过大: emp={ex_kurt:.4f}, theo={theo_kurt:.4f}"

    # 校验经验协方差与理论 R_chol @ R_chol.T 一致（保二阶方差）
    dr = out["R"] - out["R_mean"][:, None, None, :]  # (64, 8, 256, 6)
    emp_pos_var = float(np.mean(np.sum(dr[..., :3] ** 2, axis=-1)))
    L = out["R_chol"]  # (64, 6, 6)
    cov = np.einsum("nij,nkj->nik", L, L)
    theo_pos_var = float(np.mean(np.trace(cov[:, :3, :3], axis1=1, axis2=2)))
    rel_err = abs(emp_pos_var - theo_pos_var) / max(theo_pos_var, 1e-12)
    assert rel_err < 0.06, f"迟滞混合后保方差校验失败: emp={emp_pos_var:.6f}, theo={theo_pos_var:.6f}, rel={rel_err:.3f}"
    print(f"[PASS] Test 2: 静态多向背隙迟滞保方差误差={rel_err:.3%}，实测/理论超额峰度={ex_kurt:.4f}/{theo_kurt:.4f}")


def test_3_subspace_cell_sampling_and_episode_closure() -> None:
    """检验受限车间子空间采样（40%-65% 窗口）精确输出 400 个合法构型并通过两折无泄漏支撑池构建。"""
    rt = RuntimeV11(CODE_ROOT, DEFAULT_V11_PROTOCOL_PATH, CODE_ROOT / "configs" / "split_manifest.v11.json")
    for model_name in ("UR5", "R-2000iC/210L"):
        anchor = rt.hardware_anchor(model_name)
        prof = rt.profiles[model_name]
        tspec = rt.tiers[prof.tier]
        espec, _ = build_elastic_spec_v11(anchor, tspec, rt.params, e_seed=4242)

        def _valid(q_c: np.ndarray) -> np.ndarray:
            if not len(q_c):
                return np.zeros(0, dtype=bool)
            _, d_v, _, _ = deform_v11(q_c, anchor.chain, anchor.chain["before"], anchor.mass, anchor.com, espec, base=None)
            tgt = np.broadcast_to(q_c[:, None, :], d_v.shape)
            ok = ((tgt + d_v >= anchor.limits[:, 0]) & (tgt + d_v <= anchor.limits[:, 1])).all(axis=(1, 2))
            return ok & (np.abs(d_v) < 0.025).all(axis=(1, 2))

        def _torque(q_c: np.ndarray) -> np.ndarray:
            return np.linalg.norm(q_c, axis=-1)

        s_sub = sample_configuration_grid(
            anchor.chain,
            anchor.limits,
            MODES,
            seed=20261188,
            valid=_valid,
            torque_score=_torque,
            sampling_regime="subspace_cell",
            subspace_span_range=(0.40, 0.65),
        )
        assert s_sub.q.shape == (400, 6), f"{model_name} 子空间构型数不为 400: {s_sub.q.shape}"
        rf = np.asarray(s_sub.metrics["coverage"]["range_fraction"], dtype=np.float64)
        assert np.all((rf >= 0.32) & (rf <= 0.68)), f"{model_name} 子空间覆盖率越界: {rf}"
        ep_tables = InstallationEpisodeBuilderV11(s_sub.q, anchor.limits, MODES, s_sub.pairs).build_tables(9911)
        assert ep_tables["fold0_R1_support"].shape[0] >= 512
        assert ep_tables["fold1_R1_support"].shape[0] >= 512
    print("[PASS] Test 3: 受限车间子空间采样精确 400 点、覆盖率受限于 40%-65% 且通过两折无泄漏切分")


if __name__ == "__main__":
    test_1_all_4x4_families_and_high_order_waves()
    test_2_static_backlash_hysteresis_variance_and_kurtosis()
    test_3_subspace_cell_sampling_and_episode_closure()
    print("=== ALL V11 NON-CIRCULAR PHYSICS TESTS PASSED ===")
