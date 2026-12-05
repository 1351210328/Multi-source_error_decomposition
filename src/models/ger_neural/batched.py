"""Pack nested support budgets within a single installation and fold.

Only rowwise encodings are shared. Each task has a separate attention mask,
context, prior and, in training, recognition distribution. No GP gradients.
"""
from functools import partial
import math

import torch
from torch.utils.checkpoint import checkpoint

from src.models.ger_v0.public import BUDGETS


def _groups(model, budgets):
    group_size = model.config.get("prefix_group_size", 5)
    if type(group_size) is not int or not 1 <= group_size <= len(BUDGETS):
        raise ValueError("Invalid prefix group size")
    for start in range(0, len(budgets), group_size):
        yield budgets[start:start+group_size]


def _mask(obs, budgets):
    count = torch.as_tensor(budgets, device=obs.device)
    return torch.arange(max(budgets), device=obs.device)[None, :] >= count[:, None]


def _contexts(model, encoded, obs, budgets):
    """All Deep Sets contexts in one reduction, including sum/count controls."""
    if model.variant == "B5":
        return encoded.new_zeros((len(budgets), encoded.shape[1]))
    support = encoded[:max(budgets)]
    observed = obs[:max(budgets)]
    h = model.set.phi(torch.cat((support, observed), -1))
    values = torch.cat((h, observed), -1)
    keep = ~_mask(obs, budgets)
    pooled = (keep.double() @ values.double()).to(values.dtype)
    count = keep.sum(1, keepdim=True).to(values.dtype)
    if model.variant != "B1":
        pooled = pooled / count
    size = torch.zeros_like(count) if model.variant == "B2" else count.log() / math.log(512.)
    return model.set.rho(torch.cat((pooled, size), dim=-1))


def _read(model, encoded, obs, budgets, labels=None, *, include_support=False):
    count, width = len(budgets), max(budgets)
    keys = encoded[:width].expand(count, -1, -1)
    values = obs[:width].expand(count, -1, -1)
    query = encoded[len(obs):].expand(count, -1, -1)
    if include_support:
        query = torch.cat((keys, query), 1)
    pad = _mask(obs, budgets) if count > 1 else None
    target = None if labels is None else labels.expand(count, -1, -1)
    return model.attention(keys, values, query, pad=pad, target=target)


def _attention_loss(model, budgets, encoded, obs, labels):
    # The legacy module returns a single RMS for its entire batch. F7 uses the
    # *mean of per-budget RMS*, so capture the same projection before reduction.
    rms = []

    def measure(module, args, projection):
        rms.append(projection.detach().square().mean((1, 2)).sqrt().mean())

    if model.kind == "F":
        with model.attention.loading.register_forward_hook(measure):
            estimate, info = _read(model, encoded, obs, budgets, labels)
    else:
        estimate, info = _read(model, encoded, obs, budgets, labels)
    zero = labels.new_zeros(())
    ge = (estimate - labels).square().mean() + info.get("trace", zero)
    return torch.stack((ge, info.get("kl", zero), rms[0] if rms else zero,
                        info.get("prior_ge", ge.detach())))


def packed_loss(model, encoded, labels, epoch, budgets=BUDGETS):
    """Average exactly once per budget, even for the shorter final group.

    For memory-constrained devices enable prefix_checkpoint in the run config.
    Backward recomputes one group at a time using its saved dropout RNG state.
    A failed allocation propagates; never change the batch or RNG mid-update.
    """
    x, obs, _ = encoded
    if (model.kind not in ("B", "E", "F") or model.variant in ("B8", "X1")
            or not budgets or min(budgets) < 1 or max(budgets) > len(obs)):
        raise ValueError("Incompatible packed task")
    zero = labels.new_zeros(())
    if model.kind == "B":
        context = _contexts(model, x, obs, budgets)
        query = x[len(obs):]
        if model.variant == "B7":
            query = torch.zeros_like(query)
        ge = (model.set.decode(query, context) - labels).square().mean()
        return dict(loss=ge, ge=ge, kl=zero, residual=zero, loading_rms=zero, prior_ge=ge.detach())

    totals = []
    for group in _groups(model, budgets):
        run = partial(_attention_loss, model, group)
        if model.config.get("prefix_checkpoint", False) and torch.is_grad_enabled():
            values = checkpoint(run, x, obs, labels, use_reentrant=False, preserve_rng_state=True)
        else:
            values = run(x, obs, labels)
        totals.append(values * len(group))
    ge, kl, loading, prior = (torch.stack(totals).sum(0) / len(budgets)).unbind()
    warmup = model.config.get("kl_warmup", 5)
    beta = model.config.get("kl_weight", .01) * (min(1., epoch / warmup) if warmup else 1.)
    return dict(loss=ge + beta*kl, ge=ge, kl=kl, residual=zero, loading_rms=loading.detach(),
                prior_ge=prior.detach())


@torch.inference_mode()
def packed_prefixes(model, encoded, *, with_factor=False):
    """Decode once per bucket. Discard all padded support outputs before scoring."""
    x, obs, _ = encoded
    if (model.training or model.kind not in ("B", "E", "F") or model.variant == "B8"
            or len(obs) != BUDGETS[-1]):
        raise ValueError("Expected a complete eval-mode neural support panel")
    results = {}
    groups = [BUDGETS] if model.kind == "B" else _groups(model, BUDGETS)
    for budgets in groups:
        if model.kind == "B":
            context = _contexts(model, x, obs, budgets)
            values = model.set.decode(torch.zeros_like(x) if model.variant == "B7" else x, context)
            info = {}
        else:
            values, info = _read(model, x, obs, budgets, include_support=True)
        start = max(budgets)
        centers = values.cpu().numpy() * model.ge_scale
        factors = None
        if with_factor and model.kind == "F":
            factors = info["factor"][:, start:].cpu().numpy() * model.ge_scale[None, None, :, None]
        for i, n in enumerate(budgets):
            results[n] = centers[i, :n], centers[i, start:]
            if with_factor:
                results[n] += (None if factors is None else factors[i],)
    return results
