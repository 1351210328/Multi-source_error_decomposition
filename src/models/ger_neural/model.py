"""Support-conditioned system centers. The random field is fitted separately."""
import math

import numpy as np
import torch
from torch import nn

from src.models.ger_physics.model import Prepared, split
from src.models.ger_set.model import DeepSets
from src.models.ger_v0.public import BUDGETS

from .attention import SetAttention
from .graph import ChainGraph, available, graph_rows
from .inputs import Inputs


class NeuralCenter(nn.Module):
    def __init__(self, kind, base, scales, config, physics=None, fallback=None):
        super().__init__()
        self.variant = config.get("ablation")
        self.kind = {"E7": "B", "F1": "E"}.get(self.variant, kind)
        if self.kind not in ("B", "E", "F", "G"):
            raise ValueError("Unknown neural architecture")
        self.config = dict(config)
        self.base, self.physics = base, physics
        # An externally checkpointed B must never enter G's optimizer or train mode.
        self._dependency = (fallback,)
        self.ge_scale = np.r_[scales["G"], scales["E"]]
        self.y_scale = np.asarray(scales["Y"])
        if not all(np.isfinite(s).all() and (s > 0).all() for s in (self.ge_scale, self.y_scale)):
            raise ValueError("Invalid Train scales")
        width = 256 if self.variant == "E7" else config.get("hidden", 96)
        self.dropout = nn.Dropout(config.get("dropout", 0.))
        if self.kind in ("B", "G"):
            self.set = DeepSets(290, width)
            if self.kind == "G":
                if physics is None or fallback is None or fallback.kind != "B":
                    raise ValueError("G requires fold-matched C and B")
                self.graph = ChainGraph(width, config)
                self.set.psi[0] = nn.Linear(2*width+12, width)
                nn.init.zeros_(self.set.psi[-1].weight)
                nn.init.zeros_(self.set.psi[-1].bias)
            elif self.variant == "B8":
                self.moment = config.get("moment", "variance")
                if self.moment not in ("variance", "local"):
                    raise ValueError("Unknown B8 statistic")
                self.set.psi[0] = nn.Linear(2*width + (12 if self.moment == "variance" else 13), width)
        else:
            self.encode = nn.Sequential(nn.Linear(290, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
            self.attention = SetAttention(width, config, latent=self.kind == "F")

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self.kind == "G":
            self._dependency[0]._apply(fn, recurse=recurse)
        return self

    def _tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(x, device=next(self.parameters()).device, dtype=dtype)

    def _fallback(self, data):
        return self.kind == "G" and not available(data.robot, data.mass, data.com, self.variant == "G11")

    def _encode(self, data):
        raw = self.base.feature_scale.transform(data.raw)
        if self.variant == "B4":
            raw[:, [212, 225, 232, 251, 253, 266, 268, 272, 276, 289]] = 0
        obs = self._tensor(data.obs)
        if self.variant == "B3":
            obs = torch.cat((torch.zeros_like(obs[:, :6]), obs[:, 6:]), -1)
        if self.variant == "B4":
            obs = torch.cat((obs[:, :6], torch.zeros_like(obs[:, 6:])), -1)
        encode = self.set.encode if self.kind in ("B", "G") else self.encode
        encoded = self.dropout(encode(self._tensor(raw)))
        prepared = None
        if self.kind == "G":
            nodes, edges, design = graph_rows(data.robot, data.q, data.mass, data.com)
            encoded = self.graph(encoded, self._tensor(nodes), self._tensor(edges))
            if design is not None:
                prepared = Prepared(self.physics, data.robot, design, None, None)
        return encoded, obs, prepared

    def _prefix_contexts(self, support, obs, budgets):
        if not support.is_cuda:
            return self.set.contexts(support, obs, budgets)
        # CUDA floating-point cumsum can reject deterministic mode. Accumulate
        # each registered prefix in double precision without atomic scatter.
        phi = self.set.phi(torch.cat((support, obs), -1))
        values = torch.cat((phi, obs), -1)
        sums = torch.stack([values[:n].sum(0, dtype=torch.float64) for n in budgets]).to(obs.dtype)
        count = obs.new_tensor(budgets)[:, None]
        return self.set.rho(torch.cat((sums/count, count.log()/math.log(512.)), -1))

    def _context(self, support, obs):
        if self.variant == "B5":
            return torch.zeros_like(support[:1])
        if self.variant not in ("B1", "B2"):
            return self._prefix_contexts(support, obs, [len(obs)])
        phi = self.set.phi(torch.cat((support, obs), -1))
        pooled = torch.cat((phi, obs), -1).sum(0, keepdim=True, dtype=torch.float64).to(obs.dtype)
        log_count = math.log(len(obs)) / math.log(512.)
        if self.variant == "B2":
            pooled, log_count = pooled / len(obs), 0.
        return self.set.rho(torch.cat((pooled, obs.new_tensor([[log_count]])), -1))

    def _statistics(self, data, obs, indices):
        mask = obs[:, 6:].repeat_interleave(3, -1)
        if self.moment == "variance":
            count = mask.sum(0)
            mean = obs[:, :6].sum(0) / count.clamp_min(1)
            variance = ((obs[:, :6]-mean).square()*mask).sum(0) / count.clamp_min(1)
            return torch.cat((variance, count > 0)).expand(len(indices), -1)
        from scipy.spatial.distance import cdist
        span, kernel = self.base.joint_scale, self.base.hidden_kernel
        if data.robot.limits is not None:
            span, kernel = np.ptp(data.robot.limits, axis=1), self.base.visible_kernel
        q = data.q / span
        support, query = q[:len(obs)], q[indices]
        weights = self._tensor(kernel.spatial(query, support))
        total = weights @ mask
        nearest = self._tensor(cdist(query, support).min(1))[:, None]
        return torch.cat(((weights @ obs[:, :6]) / total.clamp_min(1e-30), total > 0, nearest), -1)

    def _physical(self, data, prepared, n, indices):
        if prepared is None:  # G11 visible geometry only
            return self._tensor(np.zeros((len(indices), 12)), torch.float64)
        support = np.arange(n)
        observed = data.innovations(prepared.center(support), self.y_scale)
        visible = np.r_[support, np.arange(len(data.obs), len(data.q))]
        public = (data.q[visible], data.raw[visible, 12:24].reshape(-1,3,4)[:,:,3])
        posterior = prepared.infer(support, data.q[:n], observed, None, public)
        center = split(prepared.design[indices], posterior.mean, self.physics.mixing)
        return self._tensor(center, torch.float64)

    def _predict(self, data, encoded, n, include_support=False, target=None):
        x, obs, prepared = encoded
        start = len(obs)
        indices = np.arange(start, len(x))
        if include_support:
            indices = np.r_[np.arange(n), indices]
        rows = x if include_support and n == start else x[start:]
        if include_support and n != start:
            rows = torch.cat((x[:n], x[start:]))
        if self.kind in ("E", "F"):
            labels = None if target is None else target[None]
            output, info = self.attention(x[None, :n], obs[None, :n], rows[None], target=labels)
            return output[0], info
        context = self._context(x[:n], obs[:n])
        if self.variant == "B7":
            rows = torch.zeros_like(rows)
        parts = [rows, context.expand_as(rows)]
        if self.variant == "B8":
            parts.append(self._statistics(data, obs[:n], indices))
        if self.kind == "G":
            physical = self._physical(data, prepared, n, indices)
            scaled = physical / self._tensor(self.ge_scale, torch.float64)
            parts.append(scaled.float())
        output = self.set.psi(torch.cat(parts, -1))
        if self.kind != "G":
            return output, {}
        if self.variant == "G5":
            output = torch.zeros_like(output)
        residual = output if self.variant != "G6" else output - scaled.float()
        return scaled.float() + residual, {"physical": physical, "delta": residual}

    @torch.inference_mode()
    def _both(self, data):
        if self._fallback(data):
            if self.variant == "G9":
                return self.base.system(data.raw), {}
            return self._dependency[0].eval()._both(data)
        return self._decode_both(data, self._encode(data), len(data.obs))

    def _decode_both(self, data, encoded, n):
        center, info = self._predict(data, encoded, n, include_support=True)
        if self.kind == "G":
            output = info["physical"].cpu().numpy() + self.ge_scale * info["delta"].cpu().numpy()
        else:
            output = self.ge_scale * center.cpu().numpy()
        return output, info

    @torch.inference_mode()
    def prefix_centers(self, episode, support, view, *, with_factor=False):
        """Reuse nominal row encodings; every attention, MAP and pool sees its own prefix."""
        if self.training or view in ("native", "no_load") or len(support) != BUDGETS[-1]:
            raise ValueError("Expected evaluation mode and an unpermuted complete prefix panel")
        data = Inputs.fold(episode, support, view, self.y_scale)
        if self._fallback(data):
            if self.variant == "G9":
                estimates = self.base.system(data.raw)
                extra = (None,) if with_factor else ()
                return {n: (estimates[:n], estimates[len(support):], *extra) for n in BUDGETS}
            return self._dependency[0].eval().prefix_centers(episode, support, view, with_factor=with_factor)
        encoded = self._encode(data)
        if self.kind in ("B", "E", "F") and self.variant != "B8" and self.config.get("packed", True):
            from .batched import packed_prefixes
            return packed_prefixes(self, encoded, with_factor=with_factor)
        results = {}
        for n in BUDGETS:
            estimates, info = self._decode_both(data, encoded, n)
            results[n] = estimates[:n], estimates[n:]
            if with_factor:
                factor = None
                if self.kind == "F":
                    factor = info["factor"][0, n:].cpu().numpy()*self.ge_scale[None, :, None]
                results[n] += (factor,)
        return results

    def centers(self, request):
        data = Inputs.public(request, self.y_scale)
        estimates, _ = self._both(data)
        n = len(data.obs)
        return estimates[:n], estimates[n:]

    def centers_fold(self, episode, support, view):
        data = Inputs.fold(episode, support, view, self.y_scale)
        estimates, _ = self._both(data)
        return estimates[:len(support)], estimates[len(support):]

    def system_factor(self, request):
        """F-only physical-unit factor [query,12,latent]. Independent of the GP."""
        if self.kind != "F":
            raise ValueError("Only F has a system latent")
        data = Inputs.public(request, self.y_scale)
        _, info = self._both(data)
        return info["factor"][0, len(data.obs):].cpu().numpy() * self.ge_scale[None, :, None]

    def system_covariance(self, request, indices):
        factor = self.system_factor(request)[np.asarray(indices)]
        flat = factor.reshape(-1, factor.shape[-1])
        cov = flat @ flat.T
        if self.variant in ("F3", "F4"):
            cov *= np.kron(np.eye(len(factor)), np.ones((12, 12)))
        return cov

    def _losses(self, data, target, epoch, budgets):
        if self._fallback(data):
            with torch.no_grad():
                if self.variant == "X1":
                    from .controls import y_only_loss
                    model = self._dependency[0].eval()
                    return y_only_loss(model, data, model._encode(data), target, budgets, epoch)
                if self.variant != "G9":
                    return self._dependency[0].eval()._losses(data, target, epoch, budgets)
                prediction = self.base.system(data.raw[len(data.obs):])
                ge = self._tensor(((prediction-target)/self.ge_scale)**2).mean()
                return dict(loss=ge, ge=ge, kl=ge*0, residual=ge*0, loading_rms=ge*0, prior_ge=ge)
        encoded = self._encode(data)
        if self.variant == "X1":
            from .controls import y_only_loss
            return y_only_loss(self, data, encoded, target, budgets, epoch)
        if np.shape(target) != (len(data.raw)-len(data.obs), 12):
            raise ValueError("Expected one unscaled G/E label per Train query row")
        labels = self._tensor(target/self.ge_scale)
        if (len(budgets) > 1 and self.kind in ("B", "E", "F") and self.variant != "B8"
                and self.config.get("packed", True)):
            from .batched import packed_loss
            return packed_loss(self, encoded, labels, epoch, budgets)
        if self.kind == "B" and self.variant not in {"B1", "B2", "B5", "B7", "B8"}:
            x, obs, _ = encoded
            contexts = self._prefix_contexts(x[:len(obs)], obs, budgets)
            center = self.set.decode(x[len(obs):], contexts)
            ge = (center-labels).square().mean()
            zero = ge.new_zeros(())
            return dict(loss=ge, ge=ge, kl=zero, residual=zero, loading_rms=zero, prior_ge=ge)
        warmup = self.config.get("kl_warmup", 5)
        beta = self.config.get("kl_weight", 0.01) * (min(1., epoch/warmup) if warmup else 1.)
        penalty = 0. if self.variant == "G7" else self.config.get("residual_weight", .01)
        results = []
        zero = labels.new_zeros(())
        for n in budgets:
            center, info = self._predict(data, encoded, n, target=labels)
            ge = (center-labels).square().mean() + info.get("trace", zero)
            kl = info.get("kl", zero)
            residual = info["delta"].square().mean() if "delta" in info else zero
            results.append(dict(loss=ge + beta*kl + penalty*residual, ge=ge, kl=kl, residual=residual,
                                loading_rms=info.get("loading_rms", zero), prior_ge=info.get("prior_ge", ge)))
        return {key: torch.stack([r[key] for r in results]).mean() for key in results[0]}

    def loss(self, request, target, epoch):
        data = Inputs.public(request, self.y_scale)
        return self._losses(data, target, epoch, [len(data.obs)])

    def loss_fold(self, episode, support, view, target, epoch, *, budgets=BUDGETS):
        if len(support) != BUDGETS[-1]:
            raise ValueError("Training requires all 13 nested budgets")
        data = Inputs.fold(episode, support, view, self.y_scale)
        return self._losses(data, target, epoch, budgets)
