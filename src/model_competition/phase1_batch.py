"""Installation-balanced batches for the full-view, 512-support competition."""
from collections import Counter
import gc
from time import perf_counter, sleep

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from src.models.ger_neural.graph import graph_rows
from src.models.ger_neural.inputs import Inputs
from src.models.ger_physics.model import Prepared
from .tasks import train_episodes


def fold_losses(model, folds):
    """Return one loss per fold; support tokens never cross a batch boundary."""
    observations = model._tensor(np.stack([x.obs for x, _ in folds]))
    support_count = observations.shape[1]
    if support_count != 512 or model.variant or model.config["dropout"] != 0:
        raise ValueError("Expected a frozen full-view phase-one batch")
    raw = [model.base.feature_scale.transform(data.raw).astype(np.float32, copy=False)
           for data, _ in folds]
    lengths = [len(x) for x in raw]
    encoder = model.set.encode if model.kind in ("B", "G") else model.encode
    encoded = encoder(model._tensor(np.concatenate(raw)))
    physical = []
    if model.kind == "G":
        # Row graphs are disjoint. FK and C conditioning stay local to each robot.
        nodes, edges = [], []
        for data, _ in folds:
            n, e, basis = graph_rows(data.robot, data.q, data.mass, data.com)
            nodes.append(n.astype(np.float32, copy=False))
            edges.append(e.astype(np.float32, copy=False))
            prepared = Prepared(model.physics, data.robot, basis, None, None)
            indices = np.arange(support_count, len(data.raw))
            center = model._physical(data, prepared, support_count, indices)
            physical.append((center / model._tensor(model.ge_scale, torch.float64)).float())
        encoded = model.graph(encoded, model._tensor(np.concatenate(nodes)),
                              model._tensor(np.concatenate(edges)))
    encoded = encoded.split(lengths)

    support = torch.stack([x[:support_count] for x in encoded])
    queries = [x[support_count:] for x in encoded]
    query = pad_sequence(queries, batch_first=True)
    if model.kind == "E":
        prediction, _ = model.attention(support, observations, query)
    else:
        values = model.set.phi(torch.cat((support, observations), dim=-1))
        mean = torch.cat((values, observations), dim=-1).mean(1, dtype=torch.float64).float()
        # log(512)/log(512) = 1 for every fold in this competition.
        context = model.set.rho(torch.cat((mean, torch.ones_like(mean[:, :1])), dim=-1))
        parts = [query, context[:, None].expand_as(query)]
        if physical:
            center = pad_sequence(physical, batch_first=True)
            parts.append(center)
        delta = model.set.psi(torch.cat(parts, dim=-1))
        prediction = center + delta if physical else delta

    errors, penalties = [], []
    for i, (_, target) in enumerate(folds):
        if target.shape != (len(queries[i]), 12):
            raise ValueError("Expected one G/E label per unpadded query row")
        truth = model._tensor(target / model.ge_scale)
        errors.append((prediction[i, :len(target)] - truth).square().mean())
        if physical:
            penalties.append(delta[i, :len(target)].square().mean())
    ge = torch.stack(errors)
    penalty = torch.stack(penalties) if penalties else torch.zeros_like(ge)
    return ge, penalty


def gradients(network, folds, denominator, active):
    with torch.set_grad_enabled(active):
        ge, residual = fold_losses(network, folds)
        loss = ge + network.config.get("residual_weight", 0.) * residual
        metrics = torch.stack((loss.sum(), ge.sum(), residual.sum())).detach().cpu().tolist()
        if not np.isfinite(metrics).all():
            raise FloatingPointError("Non-finite phase-one loss")
        start = perf_counter()
        # autograd.grad leaves existing Parameter.grad intact if backward runs out of memory.
        grads = torch.autograd.grad(loss.sum() / denominator, tuple(network.parameters())) if active else ()
        if active and loss.is_cuda:
            torch.cuda.synchronize(loss.device)
        return metrics, grads, perf_counter() - start


class FoldBatcher:
    """Size real forward/backward work using incremental peaks seen in this epoch."""
    def __init__(self, device):
        self.device = device
        self.per_row = {}
        self.next_count = {}
        self.oom_ceiling = {}
        self.peak_bytes = self.reserved_peak = self.retries = 0
        self.sizes = Counter()

    def accumulate(self, network, folds, denominator, active, sums, seconds):
        cuda = self.device.type == "cuda"
        key = network.kind
        limit = self.next_count.get(key, 1)
        offset = 0
        while offset < len(folds):
            count = min(limit, len(folds) - offset)
            if cuda:
                free, total = torch.cuda.mem_get_info(self.device)
                baseline = torch.cuda.memory_allocated(self.device)
                cached = torch.cuda.memory_reserved(self.device) - baseline
                reserve = max(4 * 1024**3, int(0.15 * total))
                # Cached blocks are only partly reusable when shapes vary.
                room = free + int(.85 * cached) - reserve
                rows = max(len(x[0].raw) for x in folds[offset:offset+count])
                minimum = self.per_row.get(key, 0.) * len(folds[offset][0].raw)
                if room <= minimum:
                    if minimum + reserve >= total - baseline:
                        raise RuntimeError("One training fold exceeds the GPU capacity with headroom")
                    print(f"Waiting for CUDA memory: {free // 1024**2} MiB free", flush=True)
                    sleep(30)
                    continue
                if key in self.per_row:
                    count = min(count, max(1, int(room / (1.15 * self.per_row[key] * rows))))
                self.peak_bytes = max(self.peak_bytes, torch.cuda.max_memory_allocated(self.device))
                self.reserved_peak = max(self.reserved_peak, torch.cuda.max_memory_reserved(self.device))
                torch.cuda.reset_peak_memory_stats(self.device)
            chunk = folds[offset:offset+count]
            start = perf_counter()
            try:
                metrics, grads, backward = gradients(network, chunk, denominator, active)
            except torch.cuda.OutOfMemoryError:
                if not cuda or count == 1:
                    raise
            else:
                for parameter, grad in zip(network.parameters(), grads):
                    if parameter.grad is None:
                        parameter.grad = grad
                    else:
                        parameter.grad.add_(grad)
                del grads
                if cuda:
                    peak = torch.cuda.max_memory_allocated(self.device)
                    self.peak_bytes = max(self.peak_bytes, peak)
                    self.reserved_peak = max(self.reserved_peak, torch.cuda.max_memory_reserved(self.device))
                    # Use the largest padded row count in the chunk actually evaluated.
                    rows = max(len(x[0].raw) for x in chunk)
                    unit = max(1., (peak - baseline) / (count * rows))
                    self.per_row[key] = max(self.per_row.get(key, 0.), unit)
                loss, ge, residual = metrics
                sums.update(dict(loss=loss, ge=ge, residual=residual, prior_ge=ge, kl=0., loading_rms=0.))
                seconds["backward"] += backward
                seconds["forward"] += perf_counter() - start - backward
                self.sizes[f"{key}/{count}"] += 1
                offset += count
                if cuda and count == limit:
                    limit = min(limit * 2, self.oom_ceiling.get(key, limit * 2))
                self.next_count[key] = limit
                continue
            # Outside the exception handler, so traceback tensors can be reclaimed.
            gc.collect()
            torch.cuda.empty_cache()
            self.retries += 1
            limit = max(1, count // 2)
            self.oom_ceiling[key] = limit
            self.next_count[key] = limit

    def installation_batch(self, trainer, data, records, indices, sums, counts, routes, seconds):
        start = perf_counter()
        active, frozen = [], []
        model = trainer.model
        for index in indices:
            row = records[index]
            episodes = train_episodes(data, row)
            ge, _ = data.train_labels(row)
            for ep in episodes:
                inputs = Inputs.fold(ep, ep.support[:512], "full", model.y_scale)
                group = frozen if model._fallback(inputs) else active
                group.append((inputs, ge[tuple(ep.query.T)]))
        seconds["read"] += perf_counter() - start
        denominator = 2 * len(indices)
        if frozen:
            self.accumulate(model._dependency[0].eval(), frozen, denominator, False, sums, seconds)
            routes["full/frozen_fallback"] += len(frozen)
        if active:
            self.accumulate(model, active, denominator, True, sums, seconds)
            routes["full/active"] += len(active)
        counts["full/prefix512"] += denominator
