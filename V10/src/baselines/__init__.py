"""V10 外部全球顶刊跨领域 SOTA 对照基线统一注册表与黑盒预测器构建工厂。

完整覆盖 6 大截然不同的技术路线（8 个权威 SOTA 方法，全部对应真实顶级期刊/顶会）：
- 非元训练 / 逐机在线辨识（S1–S4）：
  - `poe_vjm_ls`        : Kamali & Bonev (2019, IEEE/ASME T-MECH) / Klimchik et al. (2015, MMT) / Dumas et al. (2011, RCIM)
  - `poe_vjm_kron_krig` : Min, Ni, Chen, Liu, & Lee (2024, IEEE TIE) / Zeng, Tian, & Liao (2016, RCIM)
  - `universal_reml_gp` : Harville (1974, Biometrika) / Stein (1999) / Rasmussen & Williams (2006, GPML)
  - `phys_res_mlp`      : Tan, Yang, & Ding (2023, RCIM) / Cao et al. (2022, IEEE TIE)
- 跨机械臂元学习 / 算子学习（S5–S8，严格在 GER-v10 Train 7,420 元训练并在 Val-2120 择优）：
  - `phys_tnp_d`        : Nguyen & Grover (2022, ICML) Transformer Neural Processes
  - `anp_multihead`     : Kim et al. (2019, ICLR) Attentive Neural Processes
  - `phys_dkt`          : Patacchiola et al. (2020, NeurIPS Spotlight) Deep Kernel Transfer
  - `phys_deeponet`     : Lu, Jin, Pang, Zhang, & Karniadakis (2021, Nature Machine Intelligence) DeepONet
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from V10.src.models.quotient_base import QuotientPredictorV10, V10ModelBase

from .classical_sota import (
    POEVJMKronKrigPredictor,
    POEVJMLSPredictor,
    PhysResMLPPredictor,
    UniversalREMLGPPredictor,
)
from .meta_sota import (
    ANPMultiHeadModel,
    PhysDKTModel,
    PhysDeepONetModel,
    PhysTNPDModel,
)

CLASSICAL_SOTA_NAMES: tuple[str, ...] = (
    "poe_vjm_ls",
    "poe_vjm_kron_krig",
    "universal_reml_gp",
    "phys_res_mlp",
)

META_SOTA_NAMES: tuple[str, ...] = (
    "phys_tnp_d",
    "anp_multihead",
    "phys_dkt",
    "phys_deeponet",
)

ALL_SOTA_NAMES: tuple[str, ...] = CLASSICAL_SOTA_NAMES + META_SOTA_NAMES

SOTA_METADATA_V10: dict[str, dict[str, Any]] = {
    "poe_vjm_ls": {
        "id": "S1",
        "display_name": "POE-VJM-LS",
        "category": "纯物理刚体+柔顺标定",
        "citation": "Kamali & Bonev (2019), IEEE/ASME T-MECH; Klimchik et al. (2015), MMT; Dumas et al. (2011), RCIM",
        "requires_meta_training": False,
        "default_kwargs": {"lam_g2": 1e-2, "lam_e": 1e-2, "lam_e_jnt": 1e-2},
    },
    "poe_vjm_kron_krig": {
        "id": "S2",
        "display_name": "POE-VJM + KronKrig",
        "category": "物理标定 + 改进 Kronecker Kriging (MLE)",
        "citation": "Min, Ni, Chen, Liu, & Lee (2024), IEEE TIE 71(4):3884-3893; Zeng, Tian, & Liao (2016), RCIM",
        "requires_meta_training": False,
        "default_kwargs": {"lam_g2": 5e-3, "lam_e": 5e-3, "init_ell": 0.65, "init_nugget": 0.12, "max_iter": 25},
    },
    "universal_reml_gp": {
        "id": "S3",
        "display_name": "Universal-REML-GP",
        "category": "纯统计一步联合 Profile REML 通用 Kriging",
        "citation": "Harville (1974), Biometrika; Stein (1999); Rasmussen & Williams (2006), GPML",
        "requires_meta_training": False,
        "default_kwargs": {"lam_g2": 2e-3, "lam_e": 2e-3},
    },
    "phys_res_mlp": {
        "id": "S4",
        "display_name": "Phys-ResMLP",
        "category": "物理机理 + 逐机残差神经网络混合补偿",
        "citation": "Tan, Yang, & Ding (2023), RCIM 80:102476; Cao et al. (2022), IEEE TIE 69(4):3865-3875",
        "requires_meta_training": False,
        "default_kwargs": {"lam_g2": 5e-3, "lam_e": 5e-3, "hidden": 64, "steps": 120, "lr": 8e-3, "weight_decay": 3e-2},
    },
    "phys_tnp_d": {
        "id": "S5",
        "display_name": "Phys-TNP-D",
        "category": "物理耦合 Transformer 神经过程（ICML 2022 官方架构）",
        "citation": "Nguyen & Grover (2022), ICML 2022, Transformer Neural Processes",
        "requires_meta_training": True,
        "default_kwargs": {"d_model": 128, "n_layers": 6, "n_heads": 4, "d_ff": 256},
        "official_train_lr": 5e-4,
    },
    "anp_multihead": {
        "id": "S6",
        "display_name": "ANP-MultiHead",
        "category": "纯数据驱动注意力神经过程（ICLR 2019 官方架构）",
        "citation": "Kim et al. (2019), ICLR 2019, Attentive Neural Processes",
        "requires_meta_training": True,
        "default_kwargs": {"d_model": 128, "n_heads": 8},
        "official_train_lr": 5e-4,
    },
    "phys_dkt": {
        "id": "S7",
        "display_name": "Phys-DKT",
        "category": "物理耦合深度核迁移贝叶斯元学习（NeurIPS 2020 官方范式）",
        "citation": "Patacchiola et al. (2020), NeurIPS 2020 Spotlight, Deep Kernel Transfer",
        "requires_meta_training": True,
        "default_kwargs": {"hidden": 128, "emb_dim": 32},
        "official_train_lr": 1e-3,
    },
    "phys_deeponet": {
        "id": "S8",
        "display_name": "Phys-DeepONet",
        "category": "物理耦合 Branch-Trunk 深度算子网络（Nature MI 2021 官方架构）",
        "citation": "Lu, Jin, Pang, Zhang, & Karniadakis (2021), Nature Machine Intelligence 3:218-229",
        "requires_meta_training": True,
        "default_kwargs": {"hidden": 128, "p_dim": 128},
        "official_train_lr": 1e-3,
    },
}

_CLASSICAL_CLS = {
    "poe_vjm_ls": POEVJMLSPredictor,
    "poe_vjm_kron_krig": POEVJMKronKrigPredictor,
    "universal_reml_gp": UniversalREMLGPPredictor,
    "phys_res_mlp": PhysResMLPPredictor,
}

_META_CLS = {
    "phys_tnp_d": PhysTNPDModel,
    "anp_multihead": ANPMultiHeadModel,
    "phys_dkt": PhysDKTModel,
    "phys_deeponet": PhysDeepONetModel,
}


def build_meta_sota_model(name: str, **kwargs: Any) -> V10ModelBase:
    """按标识实例化 4 个可元训练顶会/顶刊 SOTA 模型之一。"""
    key = str(name).strip().lower()
    if key not in _META_CLS:
        raise ValueError(f"未知可元训练 SOTA 模型 {name!r}，可选：{META_SOTA_NAMES}")
    cfg = dict(SOTA_METADATA_V10[key]["default_kwargs"])
    cfg.update(kwargs)
    return _META_CLS[key](**cfg)


def save_sota_checkpoint(
    path: str | Path,
    model: V10ModelBase,
    *,
    model_kwargs: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """原子保存可元训练 SOTA 检查点（兼容统一加载接口）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": model.route_name,
        "model_kwargs": dict(model_kwargs or {}),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_params": model.count_parameters(),
        "extra": dict(extra or {}),
    }
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_sota_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[V10ModelBase, dict[str, Any]]:
    """加载已训练的 SOTA 元学习检查点并置为 eval 模式。"""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = build_meta_sota_model(ckpt["route"], **dict(ckpt.get("model_kwargs") or {}))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def make_sota_baseline_predictor(
    name: str,
    *,
    ckpt_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    kwargs: dict[str, Any] | None = None,
) -> Callable:
    """统一黑盒预测器工厂：同时支持 S1–S4 经典/混合在线求解器与 S5–S8 已训练元学习模型。"""
    key = str(name).strip().lower()
    if key in _CLASSICAL_CLS:
        cfg = dict(SOTA_METADATA_V10[key]["default_kwargs"])
        if kwargs:
            cfg.update(kwargs)
        return _CLASSICAL_CLS[key](**cfg)
    if key in _META_CLS:
        if ckpt_path is not None:
            model, _ = load_sota_checkpoint(ckpt_path, device=device)
        else:
            model = build_meta_sota_model(key, **(kwargs or {}))
        return QuotientPredictorV10(model, device=device)
    raise ValueError(f"未知 SOTA 基线 {name!r}，合法列表：{ALL_SOTA_NAMES}")


__all__ = [
    "ALL_SOTA_NAMES",
    "ANPMultiHeadModel",
    "CLASSICAL_SOTA_NAMES",
    "META_SOTA_NAMES",
    "POEVJMKronKrigPredictor",
    "POEVJMLSPredictor",
    "PhysDKTModel",
    "PhysDeepONetModel",
    "PhysResMLPPredictor",
    "PhysTNPDModel",
    "SOTA_METADATA_V10",
    "UniversalREMLGPPredictor",
    "build_meta_sota_model",
    "load_sota_checkpoint",
    "make_sota_baseline_predictor",
    "save_sota_checkpoint",
]
