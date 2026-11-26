"""Diagnostic-only: assign the frozen local geometry/GP total residual to the unknown position."""
import torch
from .estimator import predict as geometry_gp
from ..mix import eligible
from rebuild_v7_20261121.training.model import predict

def forward(net, public):
    baseline = predict(net, public)
    if not eligible(public):
        return baseline
    parts = baseline['parts'].clone()
    delta = geometry_gp(public) - baseline['total'][:, :3]
    parts[:, 3, :3] += delta
    total = baseline['total'].clone()
    total[:, :3] = parts[:, :, :3].sum(dim=1)
    return dict(baseline, total=total, parts=parts)

