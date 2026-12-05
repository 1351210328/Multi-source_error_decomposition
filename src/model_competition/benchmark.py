"""Bounded, disposable resource probes. Never supplies hyperparameter or F decisions."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.models.ger_neural import NeuralCenter
from src.models.ger_probability import Estimator, centers, condition
from src.models.ger_v0.data import BUDGETS, VIEWS, digest
from .crossfit import _support_keys
from .evaluation_panel import masked_order
from .evaluation_scores import Panel
from .interface import Predictor
from .metrics import score_pair
from .tasks import train_episodes
from .training import Trainer, config_hash, peak_rss, publish, record, seed_all
from .validation import evaluate, public_request


def _training(data, records, network, out, device):
    seed_all(17)
    config = dict(network.config, batch=4, epochs=2)
    for key, value in dict(learning_rate=.0003, weight_decay=.0001, clip_norm=2.).items():
        config.setdefault(key, value)
    identity = dict(kind=network.kind, seed=17, diagnostic=True,
                    train=[r.directory for r in records])
    trainer = Trainer(deepcopy(network), config, identity, 4, device)
    first = trainer.run_epoch(data, records)
    path = out / "epoch1.pt"
    receipt = trainer.save(path, first)
    second = trainer.run_epoch(data, records)
    reference = {key: tensor.detach().cpu().clone() for key, tensor in trainer.model.state_dict().items()}
    del trainer
    resumed = Trainer(deepcopy(network), config, identity, 4, device)
    started = perf_counter()
    resumed.restore(path)
    resumed.synchronize()
    restore_time = perf_counter() - started
    replay = resumed.run_epoch(data, records)
    for key, tensor in resumed.model.state_dict().items():
        torch.testing.assert_close(tensor.detach().cpu(), reference[key], rtol=0, atol=0)
    for key in ("losses", "scheduler_step", "learning_rate", "parameter_change", "gradient_norm"):
        if second[key] != replay[key]:
            raise RuntimeError(f"Nonreproducible resumed {key}")
    second_receipt = resumed.save(out / "epoch2.pt", replay)
    return resumed, dict(config=config, config_sha256=config_hash(config), recovery_exact=True,
                         epoch1=receipt, epoch2=second_receipt, continuous=second,
                         restore_seconds=restore_time, effective_batch=4,
                         peak_bytes=max(first["gpu_peak_bytes"], second["gpu_peak_bytes"]))


def _single_request(model, data, row, trainer):
    ep = train_episodes(data, row)[0]
    request = list(public_request(ep, "full", row.directory))[-1]
    ge, _ = data.train_labels(row)
    labels = ge[tuple(ep.query.T)]
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.synchronize()
    if trainer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(trainer.device)
    model.eval()
    start = perf_counter()
    support, query = model.centers(request)
    trainer.synchronize()
    inference = perf_counter() - start
    if not np.isfinite(support).all() or not np.isfinite(query).all():
        raise FloatingPointError("Non-finite 512-row predictions")
    inference_peak = torch.cuda.max_memory_allocated(trainer.device) if trainer.device.type == "cuda" else 0
    if trainer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(trainer.device)
    model.train()
    start = perf_counter()
    objective = model.loss(request, labels, trainer.epoch)["loss"]
    trainer.synchronize()
    forward = perf_counter() - start
    start = perf_counter()
    objective.backward()
    trainer.synchronize()
    backward = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(trainer.device) if trainer.device.type == "cuda" else 0
    if not torch.isfinite(objective) or not all(torch.isfinite(p.grad).all() for p in model.parameters()
                                                if p.grad is not None):
        raise FloatingPointError("Non-finite 512-row gradient")
    trainer.optimizer.zero_grad(set_to_none=True)
    return dict(inference_s=inference, inference_gpu_peak_bytes=inference_peak,
                forward_s=forward, backward_s=backward, gpu_peak_bytes=peak,
                query_rows=len(labels), support_rows=len(request.support))


def _probe_statistics(data, records, model, view):
    # Held out from the two disposable optimizer steps only. Full OOF tables
    # are fitted separately and must never be replaced by these timing fixtures.
    estimates = {(mode, scheme): Estimator(mode, scheme)
                 for mode in ("X6a", "X6b") for scheme in ("B", "C")}
    for row in records:
        ge, r = data.train_labels(row)
        for episode in train_episodes(data, row):
            if view in ("native", "no_load"):
                episode = masked_order(episode, row.directory)
            requests = list(public_request(episode, view, row.directory))
            for request in (requests if view == "full" else requests[-1:]):
                keys = _support_keys(episode, row.directory, view, len(request.support))
                q, load = keys.T
                for mode in ("X6a", "X6b"):
                    if mode == "X6b" and len(keys) != BUDGETS[-1]:
                        continue
                    support, _ = centers(request, model.centers, mode)
                    for scheme in ("B", "C"):
                        estimates[mode, scheme].add(model.base, request, support, ge[q, load], r[q, 0])
    return {key: estimator.fit(model.base) for key, estimator in estimates.items()}


def _controls(network, request):
    """Single-forward mechanism probes, not retraining comparisons."""
    code = {"B": "B2", "E": "E2", "F": "F3", "G": "G5"}[network.kind]
    scales = dict(G=network.ge_scale[:6], E=network.ge_scale[6:], Y=network.y_scale)
    changed = NeuralCenter(network.kind, network.base, scales, dict(network.config, ablation=code),
                           network.physics, network._dependency[0]).eval()
    state = network.state_dict()
    changed.load_state_dict({k: state[k] for k in changed.state_dict()})
    observed = changed.centers(request)[1]
    reference = network.centers(request)[1]
    if not np.isfinite(observed).all():
        raise FloatingPointError("Invalid ablation forward")
    difference = np.abs(observed - reference).max()
    if code == "F3":
        np.testing.assert_allclose(observed, reference, atol=1e-8)
        block = changed.system_covariance(request, [0, 1])
        np.testing.assert_array_equal(block[:12, 12:], 0.)
    return dict(code=code, max_center_difference=float(difference), inference_only=True)


def _compare(data, row, model, view, stats, reference, base_a):
    episode = data.episodes(row, data.grid(row, observations=True))[0]
    if view in ("native", "no_load"):
        episode = masked_order(episode, row.directory)
    request = list(public_request(episode, view, row.directory))[-1]
    index = next(i for i, item in enumerate(data.records("Validation")) if item.directory == row.directory)
    panel = Panel(episode, reference["cuts"], np.random.SeedSequence([731, index, episode.fold]))
    estimates = {}
    timings = {}
    for mode in ("X6a", "X6b"):
        start = perf_counter()
        estimates[mode] = centers(request, model.centers, mode)
        timings[mode] = perf_counter() - start
    sa, qa = estimates["X6a"]
    sb, qb = estimates["X6b"]
    np.testing.assert_array_equal(qa, qb)
    result = dict(center_seconds=timings, support_rms_change=np.sqrt(np.mean((sa-sb)**2, axis=0)).tolist())
    # Hold true-field hyperparameters fixed for all three controls.
    historical = replace(model.base, shared_error=base_a.shared_error, row_error=base_a.row_error)
    truth = data.validation_labels(row)
    for mode, (support, query) in estimates.items():
        for scheme in ("A", "B", "C"):
            table = None if scheme == "A" else stats[mode, scheme][512]
            start = perf_counter()
            posterior = condition(historical, request, support, query, table, mode, scheme)
            pair = tuple(posterior.predict(task) for task in "AB")
            gp_seconds = perf_counter() - start
            if model.kind == "F":
                pair += (model.system_factor(request),)
            core, aux = score_pair(episode, truth, pair, panel, reference)
            result[mode + "_" + scheme] = dict(gp_seconds=gp_seconds,
                core_before_roots=core.tolist(), joint=aux["joint"].tolist(),
                coverage=aux["coverage"].tolist(), width=aux["width"].tolist())
    if view == "full":
        result["control"] = _controls(model, request)
    return result


def benchmark(data, train, monitor, network, reference, base_a, out, device, workers):
    """Run only on the registered diagnostics, saving immutable evidence for each probe."""
    if (len(train) < 8 or len(monitor) < 2 or workers < 1 or network.training
            or any(r.role != "Train" for r in train) or any(r.role != "Validation" for r in monitor)
            or len(set(r.directory for r in [*train, *monitor])) != len(train)+len(monitor)):
        raise ValueError("Invalid resource benchmark scope")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Resource benchmark requires a new directory")
    start = perf_counter()
    trainer, training = _training(data, train[:4], network, out, device)
    single = _single_request(trainer.model, data, train[0], trainer)
    model = trainer.model.cpu().eval()
    del trainer
    probes = {}
    for view in VIEWS:
        t = perf_counter()
        stats = _probe_statistics(data, train[4:8], model, view)
        fit_seconds = perf_counter() - t
        probes[view] = _compare(data, monitor[0], model, view, stats, reference, base_a)
        probes[view]["probe_estimation_seconds"] = fit_seconds
        if view == "full":
            predict = Predictor(model, stats["X6a", "C"])
    subpanel = monitor[:min(32, max(2, 2*workers))]
    processes = min(workers, len(subpanel))
    t = perf_counter()
    arrays = evaluate(data, subpanel, predict, reference, workers=processes)
    elapsed = perf_counter() - t
    path = out / "throughput.npz"
    t = perf_counter()
    publish(path, lambda stream: np.savez(stream, **arrays))
    write_time = perf_counter() - t
    size = path.stat().st_size
    throughput = dict(workers=processes, installations=len(subpanel), seconds=elapsed,
                      installations_per_second=len(subpanel)/elapsed, write_seconds=write_time,
                      bytes=size, write_bytes_per_second=size/write_time, sha256=digest(path))
    result = dict(model=model.kind, device=str(device), training=training, single_512=single,
                  views=probes, throughput=throughput, elapsed_s=perf_counter()-start, cpu_peak_bytes=peak_rss(),
                  probe_only=True, selection_eligible=False,
                  train=[r.directory for r in train[:8]], monitor=[r.directory for r in subpanel])
    record(out / "benchmark.json", result)
    return result
