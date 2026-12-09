"""Controlled read-only evaluator for audited Test-ID (1,060) and Test-OOD (2,399) splits.

Strictly separated from Train/Validation fitting readers:
- Never exposes train_labels() or fitting hooks.
- Only loads audited VERIFIED shards matching frozen SHA-256 manifests.
- Uses the exact same public_request, Panel, score_pair, and macro-aggregation rules as Validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from src.model_competition.evaluation_panel import masked_order
from src.model_competition.evaluation_scores import Panel
from src.model_competition.metrics import COORDINATES, SQUARED, score_pair
from src.model_competition.validation import public_request
from src.models.ger_v0.data import (
    BUDGETS,
    REPORT,
    ROOT,
    VIEWS,
    Episode,
    Grid,
    digest,
    json_read,
    nominal_assets,
)


@dataclass(frozen=True)
class TestRecord:
    directory: str
    model: str
    cluster: str
    role: str  # "Test-ID" or "Test-OOD"
    signature: str
    shards: dict


class ReadOnlyTestDataset:
    """Read-only audited reader strictly for finalized-model Test-ID / Test-OOD evaluation."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.verified: set[Path] = set()
        manifest_path = ROOT / "configs/split_manifest_v531.json"
        self.fingerprint = json_read(REPORT / "generation_fingerprint_manifest.json")
        if (
            digest(manifest_path) != self.fingerprint["manifest_sha256"]
            or json_read(self.root / "generation_fingerprint.json") != self.fingerprint
        ):
            raise ValueError("Dataset identity does not match frozen production manifest")
        manifest = json_read(manifest_path)
        self.assets = nominal_assets(manifest)

        expected = {}
        for m in manifest["models"]:
            cluster = str(m.get("cluster", m.get("structure", m["model"])))
            for role, slots in m["installations_by_role"].items():
                for slot in slots:
                    expected[(m["signature"], slot)] = (m["model"], role, cluster)

        self.catalog: dict[str, list[TestRecord]] = {"Test-ID": [], "Test-OOD": []}
        seen = set()
        audit = REPORT / "audit"
        summary = json_read(audit / "production_audit_summary.json")
        parts = sorted(audit.glob("installation_manifest-*.jsonl"))
        index = {item["path"]: item["sha256"] for item in summary["manifest_parts"]}
        if {p.name for p in parts} != index.keys():
            raise ValueError("Incomplete audited installation inventory")

        for part in parts:
            if digest(part) != index[part.name]:
                raise ValueError("Audit index partition hash mismatch")
            with part.open(encoding="utf-8") as stream:
                for item in map(json.loads, stream):
                    key = item["fk_signature"], item["slot"]
                    exp = expected.get(key)
                    if key in seen or exp is None or exp[:2] != (item["model"], item["role"]):
                        raise ValueError("Audit record differs from frozen installation role")
                    seen.add(key)
                    if item["status"] != "VERIFIED" or item["role"] not in self.catalog:
                        continue
                    directory = "%s.%d" % key
                    if item["directory"] != directory:
                        raise ValueError("Invalid audited installation directory")
                    self.catalog[item["role"]].append(
                        TestRecord(directory, item["model"], exp[2], item["role"], key[0], item["shards"])
                    )

        if len(self.catalog["Test-ID"]) != 1060:
            raise ValueError(f"Expected 1060 Test-ID records, got {len(self.catalog['Test-ID'])}")
        if len(self.catalog["Test-OOD"]) != 2399:
            raise ValueError(f"Expected 2399 Test-OOD records, got {len(self.catalog['Test-OOD'])}")
        self.allowed = {r.directory: r for rows in self.catalog.values() for r in rows}

    def records(self, role: str) -> list[TestRecord]:
        if role not in self.catalog:
            raise KeyError(f"ReadOnlyTestDataset only serves Test-ID / Test-OOD, got {role}")
        return self.catalog[role]

    def _path(self, record: TestRecord, filename: str) -> Path:
        if self.allowed.get(record.directory) != record or filename not in record.shards:
            raise PermissionError("Unauthorized test shard access")
        path = self.root / record.directory / filename
        if path.resolve() != path or self.root not in path.resolve().parents:
            raise PermissionError("Dataset path substitution")
        if path not in self.verified:
            if digest(path) != record.shards[filename]:
                raise ValueError(f"Audited shard hash differs: {path}")
            self.verified.add(path)
        return path

    def grid(self, record: TestRecord) -> Grid:
        with np.load(self._path(record, "observations.npz"), allow_pickle=False) as src:
            grid = Grid(
                src["q_rad"], src["nominal_m"], src["payload_kg"],
                src["payload_com_m"], self.assets[record.signature], src["pose_m"],
            )
        if grid.q.shape != (400, 6) or len(grid.loads) != 6:
            raise ValueError("Unexpected frozen grid shape")
        return grid

    def episodes(self, record: TestRecord, grid: Grid) -> tuple[Episode, Episode]:
        with np.load(self._path(record, "episodes.npz"), allow_pickle=False) as src:
            return tuple(Episode(grid, src, fold) for fold in (0, 1))

    def test_labels(self, record: TestRecord) -> dict[str, np.ndarray]:
        """Strictly for offline scoring inside evaluate_test_split."""
        with np.load(self._path(record, "truth.npz"), allow_pickle=False) as src:
            return {name: src[name] for name in ("G", "E", "R", "total")}


def _score_test_installation(
    data: ReadOnlyTestDataset,
    record: TestRecord,
    index: int,
    predict,
    reference: dict,
    view: str,
    budgets: tuple[int, ...],
) -> dict:
    if view not in VIEWS:
        raise ValueError(f"Unknown view: {view}")
    grid = data.grid(record)
    folds = data.episodes(record, grid)
    if len(folds) != 2 or sum(len(ep.query) for ep in folds) != 2400:
        raise ValueError("Incomplete test folds")
    truth = data.test_labels(record)
    fold_stats = []
    # Distinct deterministic seed namespace for Test-ID vs Test-OOD (fixed across all models)
    role_tag = 1001 if record.role == "Test-ID" else 2002
    for ep in folds:
        if view in ("native", "no_load"):
            ep = masked_order(ep, record.directory)
        panel = Panel(ep, reference["cuts"], np.random.SeedSequence([731, role_tag, index, ep.fold]))
        scores = []
        for req in public_request(ep, view, record.directory, budgets):
            pred = predict(req)
            core, aux = score_pair(ep, truth, pred, panel, reference)
            scores.append(dict(core=core, **aux))
        fold_stats.append({k: np.stack([row[k] for row in scores]) for k in scores[0]})
    return {k: (fold_stats[0][k] + fold_stats[1][k]) / 2.0 for k in fold_stats[0]}


_TEST_WORKER = None


def _init_test_worker(cb):
    global _TEST_WORKER
    import torch
    torch.set_num_threads(1)
    _TEST_WORKER = cb


def _run_test_job(job):
    return _TEST_WORKER(*job)


def evaluate_test_split(
    data: ReadOnlyTestDataset,
    role: str,
    predict,
    reference: dict,
    *,
    workers: int = 32,
    view: str = "full",
    budgets: tuple[int, ...] = (512,),
    records: list[TestRecord] | None = None,
) -> dict:
    """Evaluate a finalized predictor on Test-ID or Test-OOD with exact official scoring."""
    all_recs = data.records(role)
    catalog = {rec.directory: i for i, rec in enumerate(all_recs)}
    target = list(all_recs) if records is None else list(records)
    jobs = [(rec, catalog[rec.directory]) for rec in target]
    cb = partial(_score_test_installation, data, predict=predict, reference=reference, view=view, budgets=budgets)
    if workers <= 1:
        stats = [cb(*j) for j in jobs]
    else:
        ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
        with ctx.Pool(workers, initializer=_init_test_worker, initargs=(cb,)) as pool:
            stats = list(pool.imap(_run_test_job, jobs))
    arrays = {k: np.stack([s[k] for s in stats]) for k in stats[0]}
    return dict(
        role=role,
        ids=np.array([r.directory for r in target]),
        models=np.array([r.model for r in target]),
        clusters=np.array([r.cluster for r in target]),
        **arrays,
    )


def summarize_eval(panel_out: dict, budgets: tuple[int, ...], *, include_cluster_macro: bool = False) -> dict:
    """Compute exact model-macro (and optional cluster-macro for OOD) metrics."""
    models = panel_out["models"]
    clusters = panel_out.get("clusters")
    core = panel_out["core"]
    jcov = panel_out["joint_coverage"]
    jprob = panel_out["joint"]
    mnll = panel_out["marginal_nll"]
    uniq_m = sorted(set(models))
    out = {}
    for bi, b in enumerate(budgets):
        per_m = {m: core[models == m, bi].mean(0) for m in uniq_m}
        vals = np.stack([per_m[m] for m in uniq_m]).mean(0)
        vals = np.where(SQUARED, np.sqrt(np.maximum(vals, 0.0)), vals)
        row = {k: float(v) for k, v in zip(COORDINATES, vals)}
        row["A_joint_cov95"] = float(np.mean([jcov[models == m, bi, 0, 2].mean() for m in uniq_m]))
        row["B_joint_cov95"] = float(np.mean([jcov[models == m, bi, 1, 2].mean() for m in uniq_m]))
        row["A_es"] = float(np.mean([jprob[models == m, bi, 0, 1].mean() for m in uniq_m]))
        row["A_vs"] = float(np.mean([jprob[models == m, bi, 0, 2].mean() for m in uniq_m]))
        row["A_marginal_nll"] = float(np.mean([mnll[models == m, bi, 0].mean() for m in uniq_m]))
        row["B_marginal_nll"] = float(np.mean([mnll[models == m, bi, 1].mean() for m in uniq_m]))
        if include_cluster_macro and clusters is not None:
            by_c: dict[str, list[np.ndarray]] = {}
            for m in uniq_m:
                c = str(clusters[models == m][0])
                by_c.setdefault(c, []).append(per_m[m])
            c_vals = np.stack([np.mean(v, axis=0) for v in by_c.values()]).mean(0)
            c_vals = np.where(SQUARED, np.sqrt(np.maximum(c_vals, 0.0)), c_vals)
            row["cluster_macro"] = {k: float(v) for k, v in zip(COORDINATES, c_vals)}
        out[str(b)] = row
    return out


def bootstrap_paired_diff(
    panel_ref: dict,
    panel_cand: dict,
    budget_idx: int = 0,
    *,
    n_boot: int = 2000,
    seed: int = 731,
) -> dict[str, dict[str, float]]:
    """Model-stratified installation-level paired Bootstrap for (ref - cand). Positive => cand better."""
    if not np.array_equal(panel_ref["ids"], panel_cand["ids"]):
        raise ValueError("Paired bootstrap requires identical installation IDs")
    models = panel_ref["models"]
    uniq_m = sorted(set(models))
    groups = [np.flatnonzero(models == m) for m in uniq_m]
    c_ref = panel_ref["core"][:, budget_idx]   # [N, 14]
    c_cand = panel_cand["core"][:, budget_idx]  # [N, 14]

    rng = np.random.default_rng(seed)
    M = len(groups)
    diffs = np.empty((n_boot, len(COORDINATES)), dtype=np.float64)
    for b in range(n_boot):
        sum_r = np.zeros(len(COORDINATES), dtype=np.float64)
        sum_c = np.zeros(len(COORDINATES), dtype=np.float64)
        for idx in groups:
            draw = rng.choice(idx, size=len(idx), replace=True)
            sum_r += c_ref[draw].mean(0)
            sum_c += c_cand[draw].mean(0)
        mr = sum_r / M
        mc = sum_c / M
        vr = np.where(SQUARED, np.sqrt(np.maximum(mr, 0.0)), mr)
        vc = np.where(SQUARED, np.sqrt(np.maximum(mc, 0.0)), mc)
        diffs[b] = vr - vc

    # Point estimate
    pr = np.mean([c_ref[idx].mean(0) for idx in groups], axis=0)
    pc = np.mean([c_cand[idx].mean(0) for idx in groups], axis=0)
    pt = np.where(SQUARED, np.sqrt(np.maximum(pr, 0.0)), pr) - np.where(SQUARED, np.sqrt(np.maximum(pc, 0.0)), pc)
    lo = np.percentile(diffs, 2.5, axis=0)
    hi = np.percentile(diffs, 97.5, axis=0)
    return {
        k: {"diff": float(pt[i]), "lo95": float(lo[i]), "hi95": float(hi[i])}
        for i, k in enumerate(COORDINATES)
    }
