"""X1 total-only supervision and X3 independent point regression controls."""
import math

import numpy as np
from scipy.linalg import block_diag
import torch
from torch import nn

from src.models.ger_v0.public import Request
from .inputs import Inputs


def conditional_mean(base, data, physical, n, y_scale):
    """Statistical control A. Linearize at detached support centers for partial observations."""
    kernel, span = base.hidden_kernel, base.joint_scale
    if data.robot.limits is not None:
        kernel, span = base.visible_kernel, np.ptp(data.robot.limits, axis=1)
    from src.models.ger_probability.geometry import canonical_law, is_canonical
    if is_canonical(base):
        kernel, span = canonical_law(base, data.robot, data.q[:n])
    elif getattr(base, "geometry", None) is not None:
        from src.models.ger_probability.geometry import specialize
        rows = np.r_[np.arange(n), np.arange(len(data.obs), len(data.q))]
        kernel, span = specialize(base, data.robot.limits, data.q[rows],
                                  data.raw[rows, 12:24].reshape(-1,3,4)[:,:,3])
    support = data.q[:n] / span
    query = data.q[len(data.obs):] / span
    system = physical[:, :6] + physical[:, 6:]
    reference = system[:n].detach()
    observations = data.innovations(reference.cpu().numpy(), y_scale)
    d, h = zip(*observations)
    projection = block_diag(*h)
    shared = np.all(support[:, None] == support[None], axis=-1)
    sigma = np.diag(kernel.scale**2)
    cov = np.kron(kernel.spatial(support, support), sigma)
    cov += np.kron(shared, np.diag(base.shared_error)) + np.kron(np.eye(n), np.diag(base.row_error))
    cross = np.kron(kernel.spatial(query, support), sigma)
    matrix = system.new_tensor(projection @ cov @ projection.T)
    corrected = system.new_tensor(np.concatenate(d)) - system.new_tensor(projection) @ (
        system[:n]-reference).flatten()
    coefficients = torch.cholesky_solve(corrected[:, None], torch.linalg.cholesky(matrix))
    mean = (system.new_tensor(cross @ projection.T) @ coefficients).reshape(-1, 6)
    return system[n:] + torch.stack((mean, .3 * mean))


def y_only_loss(model, data, encoded, target, budgets, epoch):
    if np.shape(target) != (2, len(data.raw)-len(data.obs), 6):
        raise ValueError("X1 requires the two Train Y targets per query")
    labels = model._tensor(target / model.y_scale, torch.float64)
    recognition = labels.transpose(0, 1).flatten(1).float()
    total, terms, residuals = [], [], []
    for n in budgets:
        pred, info = model._predict(data, encoded, n, include_support=True, target=recognition)
        physical = pred.double() * model._tensor(model.ge_scale, torch.float64)
        y = conditional_mean(model.base, data, physical, n, model.y_scale)
        total.append((y/model._tensor(model.y_scale, torch.float64)-labels).square().mean())
        terms.append(info.get("kl", labels.new_zeros(())))
        residuals.append(info["delta"][n:].square().mean() if "delta" in info else labels.new_zeros(()))
    y_loss, kl, residual = (torch.stack(values).mean() for values in (total, terms, residuals))
    warmup = model.config.get("kl_warmup", 5)
    beta = model.config.get("kl_weight", .01) * (min(epoch/warmup, 1) if warmup else 1)
    loss = y_loss + beta*kl + model.config.get("residual_weight", .01)*residual
    zero = labels.new_zeros(())
    return dict(loss=loss, y=y_loss, ge=zero, kl=kl, residual=residual, loading_rms=zero, prior_ge=zero)


class PointHead(nn.Module):
    """One output row per unique configuration. No load identity or hidden R parameters."""
    def __init__(self, base, scales, hidden=96):
        super().__init__()
        self.base = base
        self.y_scale = np.asarray(scales["Y"])
        self.register_buffer("scale", torch.as_tensor(scales["R"], dtype=torch.float32))
        self.support = nn.Sequential(nn.Linear(298, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.regress = nn.Sequential(nn.Linear(12+hidden, hidden), nn.SiLU(), nn.Linear(hidden, 24))

    def forward(self, request):
        parsed = request if isinstance(request, Request) else Request.parse(request)
        data = Inputs.public(parsed, self.y_scale)
        x = self.base.feature_scale.transform(data.raw[:len(data.obs)])
        pooled = self.support(self.scale.new_tensor(np.column_stack((x, data.obs)))).mean(0)
        q = self.scale.new_tensor(parsed.query_q)
        features = torch.cat((q.sin(), q.cos(), pooled.expand(len(q), -1)), -1)
        values = self.regress(features).reshape(len(q), 2, 12).transpose(0, 1)
        mean, logvar = values.chunk(2, -1)
        return mean, logvar.clamp(-12, 8)

    def loss(self, request, target):
        mean, logvar = self(request)
        if np.shape(target) != tuple(mean.shape):
            raise ValueError("R supervision must be [2,unique query count,6]")
        residual = mean - self.scale.new_tensor(target)/self.scale
        return .5*(residual.square()*(-logvar).exp() + logvar + math.log(2*math.pi)).mean()

    @torch.inference_mode()
    def predict(self, request):
        mean, logvar = self(request)
        return (mean*self.scale).cpu().numpy(), (logvar.exp()*self.scale.square()).cpu().numpy()
