"""V12 模型统一注册表、双仓隔离消融预设（B1–B9 / I1–I3 / D1）、检查点存取与黑盒预测器工厂。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.models.ec_nreml_v12 import (
    CHAMPION_EC_NREML_V12_KWARGS,
    CHAMPION_EC_NREML_V12_TRAIN_CONFIG,
    ECNREMLModelV12,
)
from src.models.quotient_batched_v12 import QuotientPredictorV12, V12ModelBase

# 全局统一 721 倍数随机种子契约（显式采用 721, 721*2, 721*3 表达式语义）
V12_SEEDS: tuple[int, int, int] = (721, 721 * 2, 721 * 3)
V12_BOOTSTRAP_SEED: int = 721 * 10

# 【发表主消融套件】五大模块全景系统级消融 B1–B9（严格保存于 results/ablation_system/）
SYSTEM_ABLATION_SPECS_V12: dict[str, dict[str, Any]] = {
    "B1_no_quotient": {
        "module": "M1+5",
        "label_cn": "B1: 无 Pitman 商空间等变白化与逆还原",
        "overrides": {"use_quotient_equivariance": False},
        "ideal_dist_only": False,
    },
    "B2_no_variogram_gat": {
        "module": "M2.1+2.2",
        "label_cn": "B2: 无稀疏变差图编码器 GAT 与 12D 听诊器",
        "overrides": {"use_variogram_gat": False},
        "ideal_dist_only": False,
    },
    "B3_no_view_softgate": {
        "module": "M2.3 (V12核心)",
        "label_cn": "B3: 无 6D/3D 视图解耦头与自适应软门控",
        "overrides": {"use_view_softgate": False},
        "ideal_dist_only": False,
    },
    "B4_no_dkl_mr_h34": {
        "module": "M3.1",
        "label_cn": "B4: 无非平稳 DKL 与多粗糙度/3×4× 复合核",
        "overrides": {"use_dkl_branch": False, "use_multi_roughness_h34": False},
        "ideal_dist_only": False,
    },
    "B5_no_adjoint_kernel": {
        "module": "M3.2",
        "label_cn": "B5: 无算子值伴随推前核",
        "overrides": {"use_adjoint_operator_kernel": False},
        "ideal_dist_only": False,
    },
    "B6_no_het_noise": {
        "module": "M3.3",
        "label_cn": "B6: 无异方差噪声与过零齿隙调制头",
        "overrides": {"use_heteroscedastic_noise": False},
        "ideal_dist_only": False,
    },
    "B7_no_onestep_reml": {
        "module": "M4.2",
        "label_cn": "B7: 无一步联合 REML（同核+同QP 两步冻结）",
        "overrides": {"use_onestep_reml": False},
        "ideal_dist_only": False,
    },
    "B8_no_nnls_qp": {
        "module": "M4.3",
        "label_cn": "B8: 无 24D 非负凸二次规划（无约束岭回归）",
        "overrides": {"use_nnls_qp": False},
        "ideal_dist_only": False,
    },
    "B9_no_reml_cal": {
        "module": "M4.1",
        "label_cn": "B9: 无 Harville–MacKay 在线 REML 证据自校准",
        "overrides": {"use_reml_snr_calibration": False},
        "ideal_dist_only": False,
    },
}

# 【内部研究专用隔离套件】老版细粒度模块 3 消融 I1–I3 + 数据分布重构对照 D1（保存于 results/internal_ablation_research/）
INTERNAL_RESEARCH_ABLATION_SPECS_V12: dict[str, dict[str, Any]] = {
    "I1_legacy_no_mr_h34": {
        "subdir": "legacy_module3",
        "label_cn": "I1 (老版A3): 单去多粗糙度与 3×4× 谐波",
        "overrides": {"use_multi_roughness_h34": False},
        "ideal_dist_only": False,
    },
    "I2_legacy_no_dkl": {
        "subdir": "legacy_module3",
        "label_cn": "I2 (老版A4): 单去非平稳 DKL 分支",
        "overrides": {"use_dkl_branch": False},
        "ideal_dist_only": False,
    },
    "I3_legacy_nyst_m40": {
        "subdir": "legacy_module3",
        "label_cn": "I3 (老版A6): Nyström 诱点数 M=160→40",
        "overrides": {"max_nyst_landmarks": 40},
        "ideal_dist_only": False,
    },
    "D1_ideal_dist_only": {
        "subdir": "data_dist_control",
        "label_cn": "D1 (数据对照): 仅在旧式理想分布子集上训练同架构",
        "overrides": {},
        "ideal_dist_only": True,
    },
}

ALL_ROUTES_V12: tuple[str, ...] = ("ec_nreml_v12",)
ROUTE_CLASSES_V12: dict[str, type[V12ModelBase]] = {
    "ec_nreml_v12": ECNREMLModelV12,
}


def register_v12_route(name: str, cls_obj: type[V12ModelBase]) -> None:
    """动态注册跨机型 SOTA 基线模型路线（S5–S8）。"""
    ROUTE_CLASSES_V12[str(name).lower().strip()] = cls_obj


def build_v12_model(route: str = "ec_nreml_v12", **kwargs: Any) -> V12ModelBase:
    """按路线名构造对应的 V12 神经网络模型。"""
    key = str(route).lower().strip()
    if key not in ROUTE_CLASSES_V12:
        # 延迟加载 S5–S8 跨机型神经基线注册
        from src.baselines import meta_sota  # noqa: F401
    if key not in ROUTE_CLASSES_V12:
        raise ValueError(f"未知 V12 路线名 {route!r}，可选: {sorted(ROUTE_CLASSES_V12.keys())}")
    return ROUTE_CLASSES_V12[key](**kwargs)


def build_v12_champion_model(**overrides: Any) -> ECNREMLModelV12:
    """构造 V12 主力冠军配置模型（EC-NREML-V12 双视图自适应软门控）。"""
    kw = dict(CHAMPION_EC_NREML_V12_KWARGS)
    kw.update(overrides)
    return ECNREMLModelV12(**kw)


def build_v12_ablation_kwargs(variant_name: str) -> tuple[dict[str, Any], bool]:
    """根据消融代号（Main / B1..B9 / I1..I3 / D1）返回 `(model_kwargs, ideal_dist_only)`。"""
    kw = dict(CHAMPION_EC_NREML_V12_KWARGS)
    if variant_name in ("main", "Main", "EC-NREML-V12"):
        return kw, False
    if variant_name in SYSTEM_ABLATION_SPECS_V12:
        sp = SYSTEM_ABLATION_SPECS_V12[variant_name]
        kw.update(sp["overrides"])
        return kw, bool(sp["ideal_dist_only"])
    if variant_name in INTERNAL_RESEARCH_ABLATION_SPECS_V12:
        sp = INTERNAL_RESEARCH_ABLATION_SPECS_V12[variant_name]
        kw.update(sp["overrides"])
        return kw, bool(sp["ideal_dist_only"])
    raise ValueError(f"未知 V12 消融变体名: {variant_name!r}")


def save_v12_checkpoint(
    path: Path | str,
    model: V12ModelBase,
    *,
    model_kwargs: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """原子保存 V12 模型权重与元信息（兼容 CPU/GPU 与 FP32/FP64 切换）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": model.route_name,
        "model_kwargs": dict(model_kwargs or {}),
        "n_params": model.count_parameters(),
        "state_dict": {k: v.detach().cpu().to(dtype=torch.float32) for k, v in model.state_dict().items()},
        "meta": dict(meta or {}),
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


def load_v12_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    force_fp64: bool = False,
) -> tuple[V12ModelBase, dict[str, Any]]:
    """加载已保存的 V12 模型检查点并返回 `(model, meta)`。"""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    route = str(ckpt["route"])
    kwargs = dict(ckpt.get("model_kwargs") or {})
    model = build_v12_model(route, **kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    if force_fp64:
        model.double()
    model.to(device)
    model.eval()
    return model, dict(ckpt.get("meta") or {})


def make_v12_predictor_from_ckpt(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
    force_fp64: bool = True,
) -> QuotientPredictorV12:
    """从检查点构建严格符合 `UnifiedRequestV12 -> PredictionV12` 的黑盒预测器（默认纯 FP64 审计精度）。"""
    model, _ = load_v12_checkpoint(ckpt_path, device=device, force_fp64=force_fp64)
    return QuotientPredictorV12(model, device=device, force_fp64=force_fp64)


__all__ = [
    "ALL_ROUTES_V12",
    "CHAMPION_EC_NREML_V12_KWARGS",
    "CHAMPION_EC_NREML_V12_TRAIN_CONFIG",
    "INTERNAL_RESEARCH_ABLATION_SPECS_V12",
    "ROUTE_CLASSES_V12",
    "SYSTEM_ABLATION_SPECS_V12",
    "V12_BOOTSTRAP_SEED",
    "V12_SEEDS",
    "build_v12_ablation_kwargs",
    "build_v12_champion_model",
    "build_v12_model",
    "load_v12_checkpoint",
    "make_v12_predictor_from_ckpt",
    "register_v12_route",
    "save_v12_checkpoint",
]
