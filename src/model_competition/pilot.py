"""Phase 3 only. No option here can submit a formal model run or score Test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial
import sys
from time import perf_counter
import traceback
import uuid

import numpy as np
import torch

from src.models.ger_neural import NeuralCenter
from src.models.ger_v0.data import ROOT, Production, digest, json_read
from src.models.ger_v0.model import Model
from src.models.ger_v0.train import revision
from .crossfit import estimate, _extract
from .graph_inputs import load_graph, prepare_graph
from .interface import Predictor
from .metrics import train_reference
from .panels import FitScope, panels, partition
from .prepare_neural import CONFIG, key_hash
from .selection import Candidate, coordinates, shortlist
from .training import Trainer, config_hash, load_state, publish, record, seed_all, versions
from .tasks import train_episodes
from .validation import evaluate, combine, public_request

PROTOCOL = json_read(CONFIG)
SCREEN_EPOCHS = PROTOCOL["screen_epochs"]
REFINE_EPOCHS = PROTOCOL["refine_epochs"]
FOLDS = ("main", "shadow0", "shadow1", "shadow2")
HISTORY = ROOT / "reports/model_competition/ger_20261204_48dafda/run_manifest.json"


def screen(kind):
    baseline = json_read(CONFIG.parent / f"{kind}.json")
    return [dict(baseline, epochs=SCREEN_EPOCHS, **change) for change in
            ({}, {"learning_rate": .0001}, {"learning_rate": .001}, {"batch": 2})]


def refine(config, overfit=False, inactive=False):
    kind = config["model"]
    variant = {"B": dict(hidden=128), "E": dict(inducing=64),
               "F": dict(latent=32), "G": dict(steps=6)}[kind]
    if overfit:
        variant = dict(dropout=.1)
    if kind == "F" and inactive:
        variant = dict(kl_weight=.001)
    return [dict(config, epochs=REFINE_EPOCHS), dict(config, epochs=REFINE_EPOCHS, **variant)]


def inputs(folder, rows):
    meta = json_read(folder / "metadata.json")
    path = folder / "inputs.npz"
    if meta["fit_hash"] != key_hash(rows) or digest(path) != meta["input_sha256"]:
        raise ValueError("Mismatched preprocessing scope")
    if not all(k["converged"] for k in meta["kernel"].values()):
        raise ValueError("Unconverged Train kernel")
    return Model.load(path), meta


def historical(path):
    expected = json_read(HISTORY)["checkpoints"]
    for name, checksum in expected.items():
        file = path / name / ("model.pt" if name.startswith("B_") else "model.npz")
        if digest(file) != checksum:
            raise ValueError(f"Historical checkpoint mismatch: {name}")
    return Model.load(path / "A/model.npz")


def graph_job(job):
    args, index = job
    data = Production(args.dataset)
    train = panels(data, pilot=True)[0]
    rows, _ = partition(train, index-1)
    base, meta = inputs(args.inputs / FOLDS[index], rows)
    folder = args.output / FOLDS[index]
    folder.mkdir()
    return prepare_graph(FitScope(data, rows), base, meta["scales"], folder)


@torch.inference_mode()
def probe_installation(row, *, data, network):
    ge, _ = data.train_labels(row)
    losses = []
    for ep in train_episodes(data, row):
        target = ge[tuple(ep.query.T)]
        estimates = network.prefix_centers(ep, ep.support[:512], "full")
        losses.extend(np.mean(((q-target)/network.ge_scale)**2) for _, q in estimates.values())
    if len(losses) != 26 or not np.isfinite(losses).all():
        raise ValueError("Incomplete Train probe")
    return float(np.mean(losses))


class Pilot:
    seed = 17

    def __init__(self, args):
        self.args = args
        self.data = Production(args.dataset)
        self.train, self.monitor = panels(self.data, pilot=True)
        keys = {r.directory for r in self.monitor}
        self.rest = [r for r in self.data.records("Validation") if r.directory not in keys]
        self.pre = json_read(args.inputs / "receipt.json")
        if (self.pre["status"] != "complete" or self.pre["fingerprint"] != self.data.fingerprint
                or self.pre["config_sha256"] != digest(CONFIG)):
            raise ValueError("Unverified diagnostic prerequisites")
        self.fits = []
        for index, name in enumerate(FOLDS):
            rows, held = partition(self.train, index-1)
            base, meta = inputs(args.inputs / name, rows)
            if (meta != self.pre["fits"][index] or meta["held_hash"] != key_hash(held)
                    or meta["monitor_hash"] != key_hash(self.monitor)):
                raise ValueError("Shadow or monitor keys changed")
            self.fits.append((rows, base, meta))
        if args.action not in ("prepare", "choose"):
            info = json_read(args.prepared / "reference.json")
            if info["fingerprint"] != self.data.fingerprint:
                raise ValueError("Invalid scoring reference")
            self.reference = info["reference"]

    def prepare(self):
        historical(self.args.history)
        cuts = json_read(self.args.history / "A/training.json")["cuts"]
        reference = train_reference(self.data, cuts)
        record(self.args.output / "reference.json",
               dict(fingerprint=self.data.fingerprint, reference=reference))
        with ProcessPoolExecutor(max_workers=4) as pool:
            return dict(graph=list(pool.map(graph_job, [(self.args, i) for i in range(4)])))

    def build(self, config, index):
        name = FOLDS[index]
        rows, base, meta = self.fits[index]
        identity = dict(commit=revision(), fingerprint=self.data.fingerprint, seed=self.seed,
                        fold=name, fit_hash=key_hash(rows), inputs=meta["input_sha256"],
                        protocol=digest(CONFIG), scoring=digest(self.args.prepared / "reference.json"))
        physics = fallback = None
        if config["model"] == "G":
            directory = self.args.prepared / name
            physics, graph_stats = load_graph(directory, base)
            if json_read(directory / "graph_receipt.json")["fit_hash"] != key_hash(rows):
                raise ValueError("Physics dependency does not match fit complement")
            identity["graph"] = digest(directory / "graph_receipt.json")
            timing_only = getattr(self.args, "action", "") == "benchmark"
            fallback_path = self.args.fallback / ("epoch2.pt" if timing_only else name+".pt")
            b = load_state(fallback_path)
            dep = b["identity"]
            if dep["config"]["model"] != "B" or dep["seed"] != self.seed:
                raise ValueError("Wrong B dependency")
            if timing_only:
                if (not dep.get("diagnostic") or index or
                        dep["train"] != [r.directory for r in self.train[:4]]):
                    raise ValueError("Timing requires the matched B probe")
            elif any(dep[k] != identity[k] for k in ("fold","fit_hash","inputs","fingerprint","protocol")):
                raise ValueError("Mismatched B fold or input statistics")
            fallback = NeuralCenter("B", base, meta["scales"], dep["config"])
            fallback.load_state_dict(b["model"])
            fallback.eval().requires_grad_(False)
            identity["fallback"] = digest(fallback_path)
            config = dict(config, graph_stats=graph_stats)
        seed_all(self.seed)
        network = NeuralCenter(config["model"], base, meta["scales"], config, physics, fallback)
        return network, identity

    def fit_epoch(self, config, epoch, folder, previous):
        networks, logs = [], {}
        for index, name in enumerate(FOLDS):
            network, identity = self.build(config, index)
            rows, base, meta = self.fits[index]
            trainer = Trainer(network, config, identity, len(rows), self.args.device)
            if epoch > 1:
                trainer.restore(previous / (name+".pt"))
            if trainer.epoch+1 != epoch:
                raise ValueError("Out-of-order epoch")
            log = trainer.run_epoch(self.data, rows)
            path = folder / (name+".pt")
            logs[name] = trainer.save(path, log)
            print(folder, name, logs[name]["losses"], flush=True)
            # Re-load the issued file before extracting any statistical evidence.
            network.cpu().eval()
            network.load_state_dict(load_state(path, trainer.identity)["model"])
            networks.append((network, base, meta["cuts"]))
            del trainer
        return networks, logs

    def evaluate_epoch(self, networks, folder, final=False, mode="X6a"):
        network, base, cuts = networks[0]
        workers = self.args.workers
        table = estimate(self.data, self.train, networks[1:], base, cuts, folder / mode,
                         workers=workers, mode=mode, archive_support=final, archive_queries=final and mode == "X6a")
        predictor = Predictor(network, table, mode)
        start = perf_counter()
        panel = evaluate(self.data, self.monitor, predictor, self.reference, workers)
        seconds = perf_counter()-start
        self.store(folder / f"{mode}_monitor.npz", panel)
        results = dict(monitor_seconds=seconds, monitor=self.scores(panel), count=424)
        if final and mode == "X6a":
            rest = evaluate(self.data, self.rest, predictor, self.reference, workers)
            full = combine([panel, rest], self.data.records("Validation"))
            results.update(full_seconds=perf_counter()-start, full=self.scores(full), count=2120)
            # Matched, single-thread CPU latency. All budgets contribute equally.
            times = []
            for row in self.monitor[::8]:
                grid = self.data.grid(row, observations=True)
                ep = self.data.episodes(row, grid)[0]
                sample = []
                for request in public_request(ep, "full", row.directory):
                    started = perf_counter()
                    predictor(request)
                    sample.append(perf_counter()-started)
                times.append(sample)
            results["median_latency"] = np.median(times, axis=0).tolist()
            self.store(folder / "full.npz", full)
        return results

    @staticmethod
    def store(path, panel):
        publish(path, lambda f: np.savez_compressed(f, **panel))

    @staticmethod
    def scores(panel):
        n = len(panel["core"])
        return coordinates(panel["core"], np.full(n, 1/n))[0].tolist()

    def train_probe(self, network):
        callback = partial(probe_installation, data=self.data, network=network)
        return float(np.mean(list(_extract(callback, self.train, self.args.workers))))

    def run_trial(self, config, out):
        start = perf_counter()
        identity = dict(commit=revision(), config=config, inputs=digest(self.args.inputs / "receipt.json"),
                        reference=digest(self.args.prepared / "reference.json"),
                        fallback=str(self.args.fallback), seed=17)
        out.mkdir(exist_ok=True)
        if (out / "config.json").exists():
            if json_read(out / "config.json") != identity:
                raise ValueError("Trial already exists with different dependencies")
        else:
            record(out / "config.json", identity)
        previous = None
        for epoch in range(1,config["epochs"]+1):
            pointer = out / f"completed_{epoch:03}.json"
            if pointer.exists():
                closed = json_read(pointer)
                previous = out / closed["path"]
                for name, checksum in closed["files"].items():
                    if digest(previous / name) != checksum:
                        raise ValueError("Completed epoch changed")
                continue
            folder = out / f"epoch_{epoch:03}_{uuid.uuid4().hex[:10]}"
            folder.mkdir()
            networks, logs = self.fit_epoch(config, epoch, folder, previous)
            final = epoch == config["epochs"]
            summary = self.evaluate_epoch(networks, folder, final=final)
            summary["train_probe"] = self.train_probe(networks[0][0])
            if final:
                summary["cross"] = self.evaluate_epoch(networks, folder, final=True, mode="X6b")
                summary["params"] = sum(p.numel() for p in networks[0][0].parameters())
            record(folder / "report.json", summary)
            hashes = {p.relative_to(folder).as_posix():digest(p)
                      for p in folder.rglob("*") if p.is_file()}
            record(pointer, dict(path=folder.name, files=hashes))
            previous = folder
            print("closed", epoch, summary["monitor"][:14], flush=True)
        return dict(key=config_hash(config), path=str(previous), seconds=perf_counter()-start,
                    summary=json_read(previous/"report.json"))

    def execute(self):
        args = self.args
        if args.action == "prepare":
            return self.prepare()
        configs = screen(args.kind)
        if args.action == "benchmark":
            from .benchmark import benchmark
            model, _ = self.build(configs[0], 0)
            return benchmark(self.data, self.train, self.monitor, model.eval(), self.reference,
                             historical(args.history), args.output / "measurement", args.device, args.workers)
        if args.stage == "refine":
            configs = json_read(args.selection)["next"]
            if len(configs) != 4 or any(c["model"] != args.kind or c["epochs"] != REFINE_EPOCHS for c in configs):
                raise ValueError("Missing or inconsistent parent decisions")
        if args.action == "trial":
            config = configs[args.index]
            return self.run_trial(config, args.trials / config_hash(config))
        return choose(configs, args.trials, args.stage)


def endpoint(root, config):
    directory = root / config_hash(config)
    pointer = json_read(directory / f"completed_{config['epochs']:03}.json")
    folder = directory / pointer["path"]
    for name in ("full.npz", "report.json", "main.pt", "main.json"):
        if digest(folder / name) != pointer["files"][name]:
            raise ValueError("Endpoint hash mismatch")
    summary = json_read(folder / "report.json")
    with np.load(folder / "full.npz", allow_pickle=False) as bundle:
        panel = {k: bundle[k] for k in ("core","ids","models","system_es")}
    return Candidate(directory.name, config["epochs"], [panel], summary["params"],
                     float(np.mean(summary["median_latency"]))), folder


def choose(configs, root, stage):
    candidates, folders = zip(*(endpoint(root, c) for c in configs))
    provenance = []
    for folder, cfg in zip(folders, configs, strict=True):
        info = json_read(folder.parent / "config.json")
        if info.pop("config") != cfg or info["commit"] != revision() or info["seed"] != 17:
            raise ValueError("Wrong configuration, release or seed")
        provenance.append(info)
    if any(info != provenance[0] for info in provenance[1:]):
        raise ValueError("Mismatched training or scoring dependencies")
    decision = shortlist(candidates, 2 if stage == "screen" else 1)
    if decision["review"]:
        return dict(decision=decision, next=[], status_detail="owner_review")
    selected = decision["selected"]
    result = dict(decision=decision, next=[], endpoints={c.key:str(f) for c,f in zip(candidates,folders)})
    for key in selected:
        index = [c.key for c in candidates].index(key)
        if stage == "screen":
            previous = [json_read(folders[index]/"main.json")["losses"]]
            for epoch in range(SCREEN_EPOCHS - 2, SCREEN_EPOCHS):
                parent = folders[index].parent
                prior = json_read(parent / f"completed_{epoch:03}.json")["path"]
                path = parent / prior / "main.json"
                if digest(path) != json_read(parent / f"completed_{epoch:03}.json")["files"]["main.json"]:
                    raise ValueError("Diagnostic trajectory changed")
                previous.append(json_read(path)["losses"])
            inactive = configs[index]["model"] == "F" and all(
                row["kl"]/configs[index]["latent"] < .001 and row["loading_rms"] < .001
                for row in previous)
            baseline = json_read(folders[0]/"report.json")["train_probe"]
            probe = json_read(folders[index]/"report.json")["train_probe"]
            harmed = key in decision["evidence"][0]["gains"][candidates[0].key]
            if harmed:
                pair = next(row for row in decision["evidence"][0]["pairs"]
                            if row["a"] == candidates[0].key and row["b"] == key)
                harmed = min(pair["upper"][:4]) < 0
            result["next"].extend(refine(configs[index], harmed and probe < baseline,
                                         inactive))
        else:
            result["candidate"] = configs[index]
            result["checkpoint"] = str(folders[index])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "trial", "benchmark", "choose"))
    for path in ("dataset","inputs","history","prepared","trials","output","selection","fallback"):
        parser.add_argument("--"+path, type=Path, required=path in ("dataset","inputs","history","output"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kind", choices=list("BEFG"), default="B")
    parser.add_argument("--stage", choices=("screen","refine"), default="screen")
    parser.add_argument("--index", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    out = args.output.resolve()
    if any(out.is_relative_to(p.resolve()) for p in (ROOT,args.dataset,args.history)):
        raise ValueError("Unsafe output directory")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    info = dict(run_id=out.name, commit=revision(), seed=17, command=sys.argv,
                versions=versions(), protocol=digest(CONFIG), model_config=digest(CONFIG.parent/f"{args.kind}.json"),
                gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None)
    record(out / "started.json", info)
    try:
        run = Pilot(args)
        info["fingerprint"] = run.data.fingerprint
        if args.trials:
            if any(args.trials.resolve().is_relative_to(p.resolve()) for p in (ROOT,args.dataset,args.history)):
                raise ValueError("Unsafe trial directory")
            args.trials.mkdir(parents=True, exist_ok=True)
        outcome = run.execute()
        record(out / "result.json", outcome)
        info.update(status="complete", result_sha256=digest(out/"result.json"))
    except BaseException:
        info.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record(out / "receipt.json", info)


if __name__ == "__main__":
    main()
