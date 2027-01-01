"""V12 五项物理对称契约（<1e-11）、B1–B9 消融开关与 S5–S8 批维前向/反传验收测试。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.baselines.meta_sota import (  # noqa: E402
    ANPMultiHeadModelV12,
    PhysDKTModelV12,
    PhysDeepONetModelV12,
    PhysTNPDModelV12,
)
from src.core.types import POS3D_VIEW_V12, POSE6D_VIEW_V12, VALID_VIEWS_V12  # noqa: E402
from src.dataset.loader import ProductionV12  # noqa: E402
from src.io.verification import run_full_contract_audit_v12  # noqa: E402
from src.models.ec_nreml_v12 import CHAMPION_EC_NREML_V12_KWARGS, ECNREMLModelV12  # noqa: E402
from src.models.quotient_batched_v12 import QuotientPredictorV12  # noqa: E402
from src.models.registry import SYSTEM_ABLATION_SPECS_V12, build_v12_ablation_kwargs  # noqa: E402

PILOT_DS = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/ger_v12_pilot_325")
PILOT_AUD = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/audit_v12_pilot")
FORMAL_DS = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/ger_v12_formal_721")
FORMAL_AUD = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/audit_v12")


def _get_test_requests() -> dict[str, object]:
    ds_dir, aud_dir = (FORMAL_DS, FORMAL_AUD) if (FORMAL_DS / "generation_fingerprint.json").exists() else (PILOT_DS, PILOT_AUD)
    if not (ds_dir / "generation_fingerprint.json").exists():
        raise RuntimeError("当前环境无服务器 GER-v12 数据集，跳过契约实测")
    ds = ProductionV12(ds_dir, report_dir=aud_dir)
    rec = ds.records("Train")[0]
    grid = ds.grid(rec, observations=True)
    ep = ds.episode(rec, grid, repeats=1, mode="standard")
    return {
        v: list(ep.public_requests(v, rec.directory, budgets=(64,)))[0]
        for v in VALID_VIEWS_V12
    }


def test_ec_nreml_v12_all_5_contracts_fp64_under_1e11() -> None:
    reqs = _get_test_requests()
    torch.manual_seed(721)
    model = ECNREMLModelV12(**CHAMPION_EC_NREML_V12_KWARGS).double()
    pred = QuotientPredictorV12(model, device="cpu", force_fp64=True)
    res = run_full_contract_audit_v12(
        pred,
        reqs[POSE6D_VIEW_V12],
        reqs[POS3D_VIEW_V12],
        neural_modules=model.neural_modules(),
        tol=1e-11,
    )
    assert res["rejection_contracts"]["passed"] is True


def test_all_system_ablations_b1_to_b9_instantiate_and_run() -> None:
    reqs = _get_test_requests()
    req6 = reqs[POSE6D_VIEW_V12]
    req3 = reqs[POS3D_VIEW_V12]
    for vname in SYSTEM_ABLATION_SPECS_V12:
        kw, _ = build_v12_ablation_kwargs(vname)
        m = ECNREMLModelV12(**kw).double()
        pred = QuotientPredictorV12(m, device="cpu", force_fp64=True)
        p6 = pred(req6)
        p3 = pred(req3)
        assert np.isfinite(p6.y_hat).all() and np.isfinite(p3.y_hat).all()
        if vname != "B1_no_quotient":
            # 除 B1 外，其余 B2–B9 均须完整保持尺度/平移/负载对称契约
            res = run_full_contract_audit_v12(pred, req6, req3, neural_modules=m.neural_modules(), tol=1e-10)
            assert res["rejection_contracts"]["passed"] is True, f"{vname} 破坏了物理对称契约!"


def test_meta_sota_s5_to_s8_closure_and_dual_view() -> None:
    reqs = _get_test_requests()
    for cls_obj in (PhysTNPDModelV12, ANPMultiHeadModelV12, PhysDKTModelV12, PhysDeepONetModelV12):
        m = cls_obj().double()
        pred = QuotientPredictorV12(m, device="cpu", force_fp64=True)
        for v in VALID_VIEWS_V12:
            out = pred(reqs[v])
            assert np.isfinite(out.y_hat).all()
            assert np.isfinite(out.pred_cov).all()
