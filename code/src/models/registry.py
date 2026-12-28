"""V11 模型统一注册表、检查点存取与黑盒预测器工厂（仅保留主力架构 EC-NREML）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.models.ec_nreml import (
    CHAMPION_EC_NREML_V4_KWARGS as CHAMPION_EC_NREML_V11_KWARGS,
    CHAMPION_EC_NREML_V4_TRAIN_CONFIG as CHAMPION_EC_NREML_V11_TRAIN_CONFIG,
    ECNREMLModelV11,
)
from src.models.quotient_base import QuotientPredictorV11, V11ModelBase

ALL_ROUTES_V11: tuple[str, ...] = ("ec_nreml",)

ROUTE_CLASSES_V11: dict[str, type[V11ModelBase]] = {
    "ec_nreml": ECNREMLModelV11,
}


def build_v11_model(route: str = "ec_nreml", **kwargs: Any) -> V11ModelBase:
    """按路线名构造对应的 V11 神经网络模型（V11 精简保留主力路线 ec_nreml）。"""
    key = str(route).lower().strip()
    if key not in ROUTE_CLASSES_V11:
        raise ValueError(f"未知 V11 路线名 {route!r}，可选: {ALL_ROUTES_V11}")
    return ROUTE_CLASSES_V11[key](**kwargs)


def build_v11_champion_model(**overrides: Any) -> ECNREMLModelV11:
    """构造 V11 主力标准配置模型（EC-NREML-Het, M=160）。"""
    kw = dict(CHAMPION_EC_NREML_V11_KWARGS)
    kw.update(overrides)
    return ECNREMLModelV11(**kw)


def save_v11_checkpoint(
    path: Path | str,
    model: V11ModelBase,
    *,
    model_kwargs: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """原子保存 V11 模型权重与路线元信息。"""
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


def load_v11_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> tuple[V11ModelBase, dict[str, Any]]:
    """加载已保存的 V11 模型检查点并返回 `(model, meta)`。"""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    route = str(ckpt["route"])
    kwargs = dict(ckpt.get("model_kwargs") or {})
    model = build_v11_model(route, **kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, dict(ckpt.get("meta") or {})


def make_v11_predictor_from_ckpt(
    ckpt_path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> QuotientPredictorV11:
    """从检查点构建严格符合 `UnifiedRequestV11 -> PredictionV11` 的黑盒预测器。"""
    model, _ = load_v11_checkpoint(ckpt_path, device=device)
    return QuotientPredictorV11(model, device=device)


__all__ = [
    "ALL_ROUTES_V11",
    "CHAMPION_EC_NREML_V11_KWARGS",
    "CHAMPION_EC_NREML_V11_TRAIN_CONFIG",
    "ROUTE_CLASSES_V11",
    "build_v11_champion_model",
    "build_v11_model",
    "load_v11_checkpoint",
    "make_v11_predictor_from_ckpt",
    "save_v11_checkpoint",
]
