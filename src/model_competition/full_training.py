"""Post-acceptance CLI for the common full Train + V1 loop. Test has no entry here."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch

from src.models.ger_probability import Stats
from src.models.ger_v0.data import ROOT, Production, digest, json_read
from .formal import _authorize, run_formal, verify_artifacts
from .graph_inputs import prepare_graph
from .interface import Predictor
from .panels import FitScope, panels, partition
from .pilot import FOLDS, Pilot, inputs
from .prepare_neural import fit_inputs, key_hash
from .tasks import train_episodes
from .training import load_state, record, versions
from .validation import combine, evaluate


CONFIG = ROOT / "configs/deep_learning_competition/formal/protocol.json"


def _hashes(folder):
    return {str(p): digest(p) for p in folder.rglob("*") if p.is_file()}


def _validate_launch(config, authorize=_authorize):
    authorize(config)
    data, prereq, output, reference = (Path(config[k]).resolve() for k in
                                       ("dataset", "prerequisites", "output", "reference"))
    if config["model"] != config["training"]["model"] or config["training"].get("ablation"):
        raise ValueError("Full training requires an admitted architecture configuration")
    if any(path.is_relative_to(root) for path in (prereq, output) for root in (data, ROOT)):
        raise ValueError("Use a separate artifact directory outside the dataset and deployment")
    if output.is_relative_to(prereq) or prereq.is_relative_to(output):
        raise ValueError("Separate prerequisite and model-run directories required")
    required = {str(reference), str(data / "generation_fingerprint.json")}
    if config["model"] == "G":
        required.add(str(Path(config["fallback"]).resolve() / "v1.json"))
    if not required <= set(config["artifacts"]):
        raise ValueError("Manifest must pin dataset, reference and applicable B dependency")
    if config.get("workers", 1) < 1:
        raise ValueError("Invalid worker count")
    return data, prereq, output


def _prepare_one(data, rows, folder):
    scope = FitScope(data, rows)
    base, scales, kernels, cuts = fit_inputs(scope)
    if not all(k["converged"] for k in kernels.values()):
        raise RuntimeError("Train GP did not converge")
    path = folder / "inputs.npz"
    base.save(path)
    record(folder / "metadata.json", dict(fit_hash=key_hash(rows), fit=len(rows),
                                         input_sha256=digest(path), cuts=cuts, kernel=kernels,
                                         scales={k: v.tolist() for k, v in scales.items()}))
    prepare_graph(scope, base, scales, folder)


def prepare(config):
    """Fit full scope and three disjoint complements sequentially to bound memory."""
    root, target, _ = _validate_launch(config)
    data = Production(root)
    reference = json_read(Path(config["reference"]))
    if reference["fingerprint"] != data.fingerprint:
        raise ValueError("Mismatched scoring reference")
    target.mkdir(parents=True, exist_ok=True)
    identity = dict(fingerprint=data.fingerprint, commit=config["commit"], protocol=digest(CONFIG),
                    reference=digest(Path(config["reference"])), dependencies=versions())
    if (target / "identity.json").exists():
        if json_read(target / "identity.json") != identity:
            raise ValueError("Prerequisite scope has changed")
    elif any(target.iterdir()):
        raise FileExistsError(target)
    else:
        record(target / "identity.json", identity)
    if not (target / "reference.json").exists():
        record(target / "reference.json", reference)
    if reference != json_read(target / "reference.json"):
        raise ValueError("Scoring reference changed")
    try:
        for i, name in enumerate(FOLDS):
            rows, _ = partition(data.records("Train"), i-1)
            folder = target / name
            if folder.exists():
                inputs(folder, rows)
                verify_artifacts(json_read(folder / "hashes.json"))
                continue
            temp = target / uuid4().hex
            temp.mkdir()
            _prepare_one(data, rows, temp)
            files = {str(folder / Path(k).name): v for k, v in _hashes(temp).items()}
            record(temp / "hashes.json", files)
            temp.rename(folder)
        if not (target / "complete.json").exists():
            record(target / "complete.json", dict(status="complete", command=sys.argv,
                                                   hashes={str(target / name / "hashes.json"):
                                                           digest(target / name / "hashes.json")
                                                           for name in FOLDS},
                                                   identity=identity))
    except Exception as error:
        record(target / f"failed_{uuid4().hex}.json", dict(error=repr(error)))
        raise


def _checkpoint_folder(files):
    verify_artifacts(files)
    main, = [Path(p) for p in files if Path(p).name == "main.pt"]
    if any(str(main.parent / (name + ".pt")) not in files for name in FOLDS):
        raise ValueError("Missing shadow checkpoint")
    return main.parent


def _load_panel(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


class FullTraining(Pilot):
    """Reuse the pilot's Train loop and OOF implementation on verified full scopes."""

    authorize = staticmethod(_authorize)

    def __init__(self, config):
        root, pre, self.out = _validate_launch(config, self.authorize)
        self.config = config
        self.training = config["training"]
        self.args = SimpleNamespace(device=config.get("device", "cuda"), prepared=pre,
                                    workers=config.get("workers", 1), fallback=None)
        self.data = Production(root)
        self.train = self.data.records("Train")
        self.probe, self.monitor = panels(self.data)
        keys = {r.directory for r in self.monitor}
        self.rest = [r for r in self.data.records("Validation") if r.directory not in keys]
        receipt = json_read(pre / "complete.json")
        verify_artifacts(receipt["hashes"])
        identity = receipt["identity"]
        if (receipt["status"] != "complete" or identity["fingerprint"] != self.data.fingerprint
                or identity["protocol"] != digest(CONFIG) or identity["commit"] != config["preparation_commit"]
                or identity["dependencies"] != versions()
                or identity["reference"] != digest(Path(config["reference"]))
                or json_read(pre / "reference.json") != json_read(Path(config["reference"]))):
            raise ValueError("Formal prerequisites changed")
        self.reference = json_read(pre / "reference.json")["reference"]
        self.fits = []
        for i, name in enumerate(FOLDS):
            rows, _ = partition(self.train, i-1)
            if len(rows) != (7419 if not i else 4946):
                raise ValueError("Invalid formal training scope")
            verify_artifacts(json_read(pre / name / "hashes.json"))
            self.fits.append((rows, *inputs(pre / name, rows)))

    def build(self, config, index):
        network, identity = super().build(config, index)
        fold = self.args.prepared / FOLDS[index]
        identity.update(run_id=self.config["run_id"], launch_sha256=self.config["launch_sha256"],
                        gp_seal=self.config["gp_seal"], graph_receipt=digest(fold / "graph_receipt.json"),
                        formal_config_sha256=self.config["formal_config_sha256"])
        return network, identity

    def set_seed(self, seed):
        self.seed = seed
        if self.config["model"] == "G":
            summary = json_read(Path(self.config["fallback"]) / "v1.json")
            if summary["model"] != "B" or summary["status"] != "V1_COMPLETE":
                raise ValueError("G requires a completed B dependency")
            epoch = min(summary["decision"]["keep"], key=int)
            self.args.fallback = _checkpoint_folder(summary["retained_artifacts"][epoch][str(seed)])

    def previous(self, seed, epoch):
        receipt = json_read(self.out / f"monitor_{epoch:03d}_{seed}" / "receipt.json")
        return _checkpoint_folder(receipt["artifacts"])

    @torch.inference_mode()
    def probe_loss(self, network):
        total = 0.
        for row in self.probe:
            ge, _ = self.data.train_labels(row)
            for ep in train_episodes(self.data, row):
                predicted = network.prefix_centers(ep, ep.support[:512], "full")
                target = ge[tuple(ep.query.T)]
                total += np.mean([np.mean(((q-target)/network.ge_scale)**2)
                                  for _, q in predicted.values()])
        value = float(total / (2*len(self.probe)))
        if not np.isfinite(value):
            raise FloatingPointError("Invalid Train probe")
        return value

    def train_epoch(self, seed, epoch):
        self.set_seed(seed)
        previous = self.previous(seed, epoch-1) if epoch > 1 else None
        folder = self.out / f"seed{seed}_epoch{epoch:03d}_{uuid4().hex}"
        folder.mkdir()
        networks, logs = self.fit_epoch(self.training, epoch, folder, previous)
        summary = self.evaluate_epoch(networks, folder)
        summary.update(probe_ge=self.probe_loss(networks[0][0]), logs=logs,
                       device=self.args.device, seed=seed, epoch=epoch,
                       gpu=torch.cuda.get_device_name(self.args.device)
                       if str(self.args.device).startswith("cuda") else None)
        record(folder / "innovation_binding.json", dict(
            model=self.config["model"], seed=seed, epoch=epoch, mode="X6a",
            gp_seal=self.config["gp_seal"], formal_config_sha256=self.config["formal_config_sha256"],
            stats_sha256=digest(folder / "X6a/stats.json"),
            weights={fold:digest(folder / (fold + ".pt")) for fold in FOLDS}))
        record(folder / "monitor.json", summary)
        return _load_panel(folder / "X6a_monitor.npz"), _hashes(folder)

    def score_full(self, seed, epoch):
        self.set_seed(seed)
        folder = self.previous(seed, epoch)
        network, identity = self.build(self.training, 0)
        saved = load_state(folder / "main.pt")
        if (saved["epoch"] != epoch or saved["identity"]["config"] != self.training
                or any(saved["identity"][k] != v for k, v in identity.items())):
            raise ValueError("Invalid candidate checkpoint")
        network.load_state_dict(saved["model"])
        table = json_read(folder / "X6a" / "stats.json")
        predictor = Predictor(network.eval(), {int(k): Stats.from_dict(s) for k, s in table.items()})
        start = perf_counter()
        rest = evaluate(self.data, self.rest, predictor, self.reference, self.args.workers,
                        **getattr(self, "evaluation_options", {}))
        panel = combine([_load_panel(folder / "X6a_monitor.npz"), rest],
                        self.data.records("Validation"))
        target = self.out / f"complete_{seed}_{epoch:03d}_{uuid4().hex}"
        target.mkdir()
        self.store(target / "full.npz", panel)
        record(target / "report.json", dict(epoch=epoch, seed=seed, scores=self.scores(panel),
                                             additional_seconds=perf_counter()-start))
        return panel, _hashes(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "dry-run", "run"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    from .preflight import LAUNCH, gate
    if args.config.resolve() != LAUNCH:
        parser.error("Only the published formal/launch_manifest.json is accepted")
    if args.action in ("preflight", "dry-run"):
        if args.manifest:
            parser.error("An owner signature is only used for run")
        report = gate(args.config)
        report.update(action=args.action, training_started=False)
        print(json.dumps(report, sort_keys=True))
        if report["status"] != "PASS":
            raise SystemExit(2)
        return
    if not args.manifest:
        parser.error("A separately owner-signed --manifest is required")
    from scripts.build_full_training_manifest import verify
    config = json_read(args.manifest)
    verify(config)
    gate(args.config, config)
    torch.set_num_threads(1)
    # A resumed worker and a second dispatcher must never publish competing events.
    import fcntl
    output = Path(config["output"])
    lock_dir = output.parent.with_name(output.parent.name + "_locks")
    lock_dir.mkdir(exist_ok=True)
    if lock_dir.resolve() != lock_dir:
        raise ValueError("Unexpected training lock directory")
    with (lock_dir / (config["model"] + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = FullTraining(config)
        run_formal(config, runner.out, runner.train_epoch, runner.score_full)


if __name__ == "__main__":
    main()
