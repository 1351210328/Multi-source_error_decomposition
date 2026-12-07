"""Installation-balanced training. A checkpoint closes a complete epoch atomically."""
from collections import Counter
import hashlib
import json
import math
import os
import platform
import random
from time import perf_counter
import uuid

import numpy as np
import scipy
import torch

from src.models.ger_set.train import training_order
from src.models.ger_v0.data import digest, json_read
from .tasks import train_episodes
from .evaluation_panel import masked_order


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def task_slot(item, epoch, fold):
    """The stable installation position, independent of this epoch's shuffle."""
    cycle = int(item) + epoch - 1
    return 2 * cycle + (fold + epoch - 1 + int(item) // 8) % 2


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def versions():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, scipy=scipy.__version__, cuda=torch.version.cuda)


def publish(path, writer):
    """Link an fsynced, private temporary file without replacing an existing artifact."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    with tmp.open("xb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(tmp, path)
    tmp.unlink()  # Only our staging link. The immutable artifact remains at path.


def record(path, value):
    blob = json.dumps(value, sort_keys=True, allow_nan=False, indent=2).encode()
    publish(path, lambda f: f.write(blob))


def peak_rss():
    if os.name == "nt":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def load_state(path, identity=None):
    manifest = json_read(path.with_suffix(".json"))
    if digest(path) != manifest["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if identity is not None and state["identity"] != identity:
        raise ValueError("Checkpoint dependencies or configuration changed")
    return state


class Trainer:
    def __init__(self, model, config, identity, count, device):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.config = config
        self.identity = dict(identity, config=config, config_sha256=config_hash(config),
                             count=count, dependencies=versions())
        decay, exempt = [], []
        for p in model.parameters():
            if p.requires_grad:
                (decay if p.ndim > 1 else exempt).append(p)
        self.optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": config["weight_decay"]},
                                            {"params": exempt, "weight_decay": 0.}],
                                           lr=config["learning_rate"])
        total = math.ceil(count / config["batch"]) * config["epochs"]
        warmup = max(1, math.ceil(total * .05))

        def multiplier(step):
            if step < warmup:
                return (step + 1) / warmup
            fraction = min(1., (step+1-warmup) / max(total-warmup, 1))
            return .05 + .475 * (1 + math.cos(math.pi*fraction))

        self.schedule = torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)
        self.epoch = self.updates = 0

    def save(self, path, log):
        start = perf_counter()
        alg, keys, pos, flag, cached = np.random.get_state()
        state = dict(identity=self.identity, model=self.model.state_dict(),
                     optimizer=self.optimizer.state_dict(), schedule=self.schedule.state_dict(),
                     epoch=self.epoch, updates=self.updates, amp=None, python_rng=random.getstate(),
                     numpy_rng=(alg, keys.tolist(), pos, flag, cached), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                     log=log)
        publish(path, lambda stream: torch.save(state, stream))
        receipt = dict(epoch=self.epoch, updates=self.updates, sha256=digest(path),
                       checkpoint_bytes=path.stat().st_size, write_hash_seconds=perf_counter()-start,
                       **log)
        record(path.with_suffix(".json"), receipt)
        return receipt

    def restore(self, path):
        saved = load_state(path, self.identity)
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.schedule.load_state_dict(saved["schedule"])
        self.epoch, self.updates = saved["epoch"], saved["updates"]
        if self.schedule.last_epoch != self.updates:
            raise ValueError("Scheduler progress mismatch")
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], self.device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def run_epoch(self, data, records):
        epoch = self.epoch + 1
        if (len(records) != self.identity["count"] or not records or epoch > self.config["epochs"]
                or any(r.role != "Train" for r in records)):
            raise ValueError("Invalid training scope or schedule")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.model.train()
        initial = [p.detach().clone() for p in self.model.parameters()]
        start = perf_counter()
        batch = self.config["batch"]
        rng = np.random.default_rng([731, epoch])
        order = rng.permutation(len(records))
        sums, counts = Counter(), Counter()
        steps, grad_norm, grad_max = 0, 0., 0.
        seconds = Counter()
        routes = Counter()
        frozen_batches = 0
        fold_batcher = None
        if self.identity.get("phase1") and self.config.get("gpu_fold_batching"):
            from .phase1_batch import FoldBatcher
            fold_batcher = FoldBatcher(self.device)
        for begin in range(0, len(records), batch):
            if self.identity.get("phase1") and begin % 512 == 0:
                print(f"epoch={epoch} fold={self.identity['fold']} installations={begin}/{len(records)}", flush=True)
            indices = order[begin:begin+batch]
            self.optimizer.zero_grad(set_to_none=True)
            if fold_batcher is not None:
                fold_batcher.installation_batch(self, data, records, indices, sums, counts, routes, seconds)
            else:
                for item in indices:
                    row = records[item]
                    t = perf_counter()
                    episodes = train_episodes(data, row)
                    ge, r = data.train_labels(row)
                    seconds["read"] += perf_counter()-t
                    for fold, ep in enumerate(episodes):
                        schedule = task_slot(item, epoch, fold)
                        phase1 = self.identity.get("phase1") is True
                        if phase1:
                            view, kind, support = "full", "prefix512", ep.support[:512]
                        else:
                            view, kind, support = training_order((ep, episodes[1-fold]), row, schedule)
                        if view in ("native", "no_load"):
                            ep = masked_order(ep, row.directory)
                        labels = ge[tuple(ep.query.T)]
                        if self.config.get("ablation") == "X1":
                            labels = (labels[:, :6]+labels[:, 6:])[None] + r[ep.query[:, 0], :2].transpose(1,0,2)
                        t = perf_counter()
                        options = {"budgets": (512,)} if phase1 else {}
                        losses = self.model.loss_fold(ep, support, view, labels, epoch, **options)
                        self.synchronize()
                        seconds["forward"] += perf_counter()-t
                        values = torch.stack([x.detach() for x in losses.values()]).cpu().numpy()
                        if not np.isfinite(values).all():
                            raise FloatingPointError("Non-finite training objective")
                        sums.update(dict(zip(losses, values.tolist(), strict=True)))
                        counts[view+"/"+kind] += 1
                        active = losses["loss"].requires_grad
                        if not active and self.config["model"] != "G":
                            raise RuntimeError("Unexpected detached training objective")
                        routes[view + ("/active" if active else "/frozen_fallback")] += 1
                        if active:
                            t = perf_counter()
                            (losses["loss"] / (2*len(indices))).backward()
                            self.synchronize()
                            seconds["backward"] += perf_counter()-t
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["clip_norm"],
                                                   error_if_nonfinite=True).item()
            if not any(p.grad is not None for p in self.model.parameters()):
                # A batch entirely routed to frozen B has no gradients or decay.
                # Its examples still contribute to the objective and coverage ledger.
                frozen_batches += 1
                continue
            grad_norm += norm
            grad_max = max(grad_max, norm)
            self.optimizer.step()
            self.schedule.step()
            self.updates += 1
            steps += 1
        change = sum((p.detach()-old).double().square().sum() for p,old in
                     zip(self.model.parameters(), initial, strict=True)).sqrt().item()
        if not steps or not math.isfinite(change) or change <= 0 or sum(counts.values()) != 2*len(records):
            raise RuntimeError("Missing tasks or invalid weight update")
        self.epoch = epoch
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        batch_log = {}
        if fold_batcher is not None:
            peak = max(peak, fold_batcher.peak_bytes)
            reserved = torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else 0
            batch_log = dict(installation_batch=batch, gpu_fold_batches=dict(fold_batcher.sizes),
                             gpu_chunk_retries=fold_batcher.retries,
                             gpu_peak_reserved_bytes=max(reserved, fold_batcher.reserved_peak))
        return dict(losses={k:v/(2*len(records)) for k,v in sums.items()}, tasks=dict(counts),
                    routes=dict(routes), frozen_batches=frozen_batches,
                    failed=0, invalid=0, update_count=steps, gradient_norm=grad_norm/steps,
                    gradient_peak=grad_max, parameter_change=change,
                    learning_rate=self.schedule.get_last_lr()[0], scheduler_step=self.schedule.last_epoch,
                    elapsed_s=perf_counter()-start, seconds=dict(seconds), cpu_peak_bytes=peak_rss(),
                    gpu_peak_bytes=peak, **batch_log)
