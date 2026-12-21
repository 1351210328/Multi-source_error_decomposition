"""V10 五条平行候选模型统一注册表、检查点存取与黑盒预测器工厂。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from V10.src.models.ec_nreml import (
    CHAMPION_EC_NREML_V4_KWARGS,
    CHAMPION_EC_NREML_V4_TRAIN_CONFIG,
    ECNREMLModelV10,
)
from V10.src.models.js_pno import JSPNOModelV10
from V10.src.models.pfg_vnp import PFGVNPModelV10
from V10.src.models.po_icnp import POICNPModelV10
from V10.src.models.quotient_base import QuotientPredictorV10, V10ModelBase
from V10.src.models.se_pddeq import SEPDDEQModelV10

ALL_ROUTES_V10: tuple[str, ...] = (
    "ec_nreml",
    "se_pddeq",
    "po_icnp",
    "pfg_vnp",
    "js_pno",
)

ROUTE_CLASSES_V10: dict[str, type[V10ModelBase]] = {
    "ec_nreml": ECNREMLModelV10,
    "se_pddeq": SEPDDEQModelV10,
    "po_icnp": POICNPModelV10,
    "pfg_vnp": PFGVNPModelV10,
    "js_pno": JSPNOModelV10,
}


def build_v10_model(route: str, **kwargs: Any) -> V10ModelBase:
    """按路线名构造对应的 V10 平行候选神经网络模型。"""
    key = str(route).lower().strip()
    if key not in ROUTE_CLASSES_V10:
        raise ValueError(f"未知 V10 路线名 {route!r}，可选: {ALL_ROUTES_V10}")
    return ROUTE_CLASSES_V10[key](**kwargs)


def build_v10_champion_model(**overrides: Any) -> ECNREMLModelV10:
    """构造经 Validation 严格选模、消融与 3 种子检验定型的 V10 最终冠军模型（EC-NREML v4-Het）。"""
    kw = dict(CHAMPION_EC_NREML_V4_KWARGS)
    kw.update(overrides)
    return ECNREMLModelV10(**kw)


def save_v10_checkpoint(
    path: Path | str,
    model: V10ModelBase,
    *,
    model_kwargs: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """原子保存 V10 模型权重与路线元信息。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": model.route_name,
        "model_kwargs": dict(model_kwargs or {}),
        "n_params": model.count_parameters(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": dict(meta or {}),
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


def load_v10_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[V10ModelBase, dict[str, Any]]:
    """加载已保存的 V10 模型检查点并返回 `(model, meta)`。"""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    route = str(ckpt["route"])
    kwargs = dict(ckpt.get("model_kwargs") or {})
    model = build_v10_model(route, **kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, dict(ckpt.get("meta") or {})


def make_v10_predictor_from_ckpt(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> QuotientPredictorV10:
    """从检查点构建严格符合 `UnifiedRequestV6 -> PredictionV10` 的黑盒预测器。"""
    model, _ = load_v10_checkpoint(ckpt_path, device=device)
    return QuotientPredictorV10(model, device=device)


__all__ = [
    "ALL_ROUTES_V10",
    "CHAMPION_EC_NREML_V4_KWARGS",
    "CHAMPION_EC_NREML_V4_TRAIN_CONFIG",
    "ROUTE_CLASSES_V10",
    "build_v10_champion_model",
    "build_v10_model",
    "load_v10_checkpoint",
    "make_v10_predictor_from_ckpt",
    "save_v10_checkpoint",
]
