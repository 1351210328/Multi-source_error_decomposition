"""Single-seed, single-budget V1 competition using the sealed v4 inputs."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.train import revision
from .crossfit import estimate
from .formal import run_formal, verify_artifacts
from .full_training import FullTraining
from .interface import Predictor
from .preflight import (FORMAL, LAUNCH, check_b, inspect_data, release_checks,
                        require, resources, verify_prerequisites)
from .tasks import train_episodes
from .training import record
from .validation import evaluate

PLAN = LAUNCH
BASE = FORMAL / "v4_prerequisite_manifest.json"


def plan():
    scope, spec = json_read(PLAN), json_read(BASE)
    require(scope["base_manifest_sha256"] == digest(BASE)
            and scope["prerequisites_manifest"] == BASE.name and scope["launch_authorized"] is False
            and scope["gp_run_id"] == spec["run_id"]
            and scope["models"] == list("BEG") and scope["seeds"] == [17]
            and scope["budgets"] == [512] and scope["view"] == "full"
            and scope["composition"] == "prefix" and scope["r_tasks"] == ["A", "B"]
            and scope["mode"] == "X6a" and scope["scheme"] == "C"
            and [scope[k] for k in ("train","validation","monitor","bootstrap","max_epochs",
                                    "full_interval","minimum_epochs","patience")] ==
                [7419,2120,424,2000,20,5,15,3]
            and scope["test_authorized"] is False and spec["test_authorized"] is False, "Invalid phase 1 scope")
    from .training import config_hash
    for kind in scope["models"]:
        binding = scope["configs"][kind]
        path = FORMAL / "phase1_ep20_wide512_batch" / (kind+".json")
        require(path == ROOT / binding["path"] and digest(path) == binding["sha256"], "Config binding mismatch")
        training = json_read(path)
        task = spec["tasks"][kind]
        expected_training = dict(task["training"], epochs=scope["max_epochs"], hidden=512,
                                 batch={"B": 256, "E": 96, "G": 16}[kind], gpu_fold_batching=True)
        if kind == "G":
            expected_training["edge_width"] = 512
        require(training == expected_training, "Unapproved hyperparameter change")
        task.update(training=training, config_sha256=binding["sha256"], training_sha256=config_hash(training))
        spec["hashes"][binding["path"]] = binding["sha256"]
    spec["workers"] = scope["scheduler"]["cpu_per_job"]
    output = Path(spec["work"]).with_name(scope["run_id"])
    require(output != Path(spec["work"]) and output.resolve() == output, "Unexpected output")
    return scope, spec, output


def manifest(kind, approval):
    scope, spec, output = plan()
    require(kind in scope["models"], "Unknown candidate")
    attestation = json_read(approval)
    require(attestation == dict(action="authorize_phase1_training", execution_commit=revision(),
            protocol_sha256=digest(PLAN), run_id=scope["run_id"], test_authorized=False),
            "Approval does not identify this phase 1 release")
    task = spec["tasks"][kind]
    config_path = ROOT / scope["configs"][kind]["path"]
    require(task["training"] == json_read(config_path) and task["config_sha256"] == digest(config_path),
            "Frozen config changed")
    artifacts = {p:digest(Path(p)) for p in [spec["reference"],
                 str(Path(spec["dataset"]) / "generation_fingerprint.json"), str(approval), str(PLAN)]}
    cfg = dict(model=kind, training=task["training"], seeds=[17], output=str(output/kind),
               run_id=scope["run_id"], commit=revision(), preparation_commit=spec["preparation_commit"],
               launch_sha256=digest(LAUNCH), phase1_sha256=digest(PLAN), gp_seal=spec["seal_sha256"],
               formal_config_sha256=task["config_sha256"], workers=spec["workers"], device="cuda",
               reference=spec["reference"], dataset=spec["dataset"], prerequisites=spec["prerequisites"],
               approval=str(approval), artifacts=artifacts, test_authorized=False)
    if kind == "G":
        b_root = output / "B"
        summary = json_read(b_root / "v1.json")
        require(summary["status"] == "V1_COMPLETE" and summary["seeds"] == [17]
                and summary["model"] == "B", "Missing formal B-17 selection")
        epoch = min(summary["decision"]["keep"], key=int)
        artifacts.update(summary["retained_artifacts"][epoch]["17"])
        artifacts[str(b_root / "v1.json")] = digest(b_root / "v1.json")
        cfg["fallback"] = str(b_root)
        b_spec = dict(spec, seeds=[17], run_id=scope["run_id"], tasks=dict(spec["tasks"],
                      B=dict(spec["tasks"]["B"], output=str(b_root))))
        check_b(cfg, b_spec)
    return cfg


def authorize(cfg):
    expected = manifest(cfg["model"], Path(cfg["approval"]))
    require(cfg == expected, "Changed execution manifest")
    verify_artifacts(cfg["artifacts"])


def cpu_seconds():
    import resource
    usages = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(u.ru_utime + u.ru_stime for u in usages)


class Competition(FullTraining):
    authorize = staticmethod(authorize)
    evaluation_options = dict(budgets=(512,))

    def build(self, config, index):
        network, meta = super().build(config, index)
        meta.update(phase1=True, phase1_sha256=digest(PLAN))
        return network, meta

    def evaluate_epoch(self, networks, folder):
        net, base, cuts = networks[0]
        table = estimate(self.data, self.train, networks[1:], base, cuts, folder / "X6a",
                         self.args.workers, **self.evaluation_options)
        start = perf_counter()
        panel = evaluate(self.data, self.monitor, Predictor(net, table), self.reference,
                         self.args.workers, **self.evaluation_options)
        self.store(folder / "X6a_monitor.npz", panel)
        return dict(monitor_seconds=perf_counter()-start, monitor=self.scores(panel), count=424)

    @torch.inference_mode()
    def probe_loss(self, network):
        total = 0.
        for row in self.probe:
            ge, _ = self.data.train_labels(row)
            for ep in train_episodes(self.data, row):
                _, q = network.centers_fold(ep, ep.support[:512], "full")
                total += np.mean(((q-ge[tuple(ep.query.T)])/network.ge_scale)**2)
        return float(total / (2*len(self.probe)))


def timed(callback, folder, kind):
    def event(seed, epoch):
        start, cpu = perf_counter(), cpu_seconds()
        scores, files = callback(seed, epoch)
        target = Path(next(iter(files))).parent
        # The callback owns its UUID directory. Find its top level even for nested X6a files.
        while target.parent != folder:
            if folder not in target.parents:
                raise ValueError("Timing receipt outside run")
            target = target.parent
        path = target / "timing.json"
        record(path, dict(kind=kind, epoch=epoch, wall_seconds=perf_counter()-start,
                          cpu_seconds=cpu_seconds()-cpu))
        files[str(path)] = digest(path)
        return scores, files
    return event


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run"))
    parser.add_argument("--model", choices=list("BEG"))
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    scope, spec, output = plan()
    cards = scope["scheduler"]["gpu_allowlist"]
    if args.action == "run":
        require(args.model in cards and os.environ.get("CUDA_VISIBLE_DEVICES") in cards[args.model],
                "Worker must be bound to an approved physical GPU UUID")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(cards["G"])
    release_checks(spec)
    gp = verify_prerequisites(spec)
    pin = json_read(Path(spec["execution_pin"]))
    require(pin["execution_commit"] == scope["gp_release"] and pin["launch_sha256"] == digest(BASE)
            and digest(Path(pin["release"]) / "DEPLOYMENT_MANIFEST.json") == pin["deployment_sha256"],
            "Previous v4 execution pin changed")
    inventory = inspect_data(spec)
    hardware = resources(spec)
    require(hardware["ready"], "Insufficient server resources")
    print(json.dumps(dict(commit=revision(), plan_sha256=digest(PLAN), gp=gp, train=inventory["train"],
                validation=inventory["validation"], resources=hardware, scope=scope)), flush=True)
    if args.action == "preflight":
        return
    if args.model is None or args.approval is None:
        parser.error("Run requires a model and the phase-specific approval receipt")
    config = manifest(args.model, args.approval.resolve())
    torch.set_num_threads(1)
    locks = output.with_name(output.name + "_locks")
    locks.mkdir(exist_ok=True)
    with (locks / (args.model+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = Competition(config)
        run_formal(config, runner.out, timed(runner.train_epoch, runner.out, "monitor"),
                   timed(runner.score_full, runner.out, "full"), phase1=True)


if __name__ == "__main__":
    main()
