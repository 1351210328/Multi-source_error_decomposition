"""GER-v6 Unified Data Readers (Train / Validation / ReadOnlyTest) & Public Episode Adapter.

Merges legacy Task A / Task B into a single unified request-prediction contract:
- Preserves strict role isolation: ProductionV6 exposes only Train & Validation;
  ReadOnlyTestDatasetV6 exposes only Test-ID & Test-OOD without training label hooks.
- Supports all 5 visibility views (full, no_orientation, no_load, no_physical, native)
  and all 13 support budgets (8..512) over the 400 x 8 x 3 installation grid.
- Computes Train pooled normalization scales (reference_v6) across G, E, R_mean, and R_arrival.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist, pdist

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.elastic_v6 import NUM_LOADS_V6  # noqa: E402
from src.ger_v6.episodes_v6 import NUM_REPEATS_V6  # noqa: E402
from src.models.ger_v0.data import VIEWS, nominal_assets, visible  # noqa: E402
from src.models.ger_v0.public import BUDGETS, Observation, Robot, Row  # noqa: E402

DEFAULT_REPORT_V6 = ROOT / "reports/ger_v6_formal"
TRAIN_VAL_ROLE_MAP = {
    "Train": "Train",
    "Validation-Selection": "Validation",
    "Validation-Calibration": "Validation",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class RecordV6:
    directory: str
    model: str
    tier: str
    cluster: str
    role: str
    signature: str
    shards: dict


@dataclass(frozen=True)
class UnifiedRequestV6:
    """Public inference input for one unified GER-v6 episode (no Task A/B split)."""
    support_budget: int
    view: str
    robot: Robot
    support: tuple[Row, ...]
    observations: tuple[Observation, ...]
    query: tuple[Row, ...]
    indices: np.ndarray    # (M_cond,) mapping each query Row to unique query_q [0..M_cfg-1]
    query_q: np.ndarray    # (M_cfg, 6) unique query joint configurations


@dataclass(frozen=True)
class GridV6:
    q: np.ndarray                  # (400, 6)
    nominal: np.ndarray            # (400, 8, 4, 4)
    loads: np.ndarray              # (8,)
    com: np.ndarray                # (8, 3)
    robot: dict
    actual: np.ndarray | None = None  # (400, 8, 3, 4, 4)

    def robot_view(self, view: str) -> dict:
        if view not in VIEWS:
            raise ValueError(f"Unrecognized visibility view: {view!r}")
        if view == "native":
            return {}
        if view == "no_physical":
            return {k: v for k, v in self.robot.items() if k == "payload_rating_kg"}
        if view == "no_load":
            return {k: v for k, v in self.robot.items() if k != "payload_rating_kg"}
        return self.robot


class EpisodeV6:
    """Unified 2-fold support/query episode over a 400 x 8 x 3 installation shard."""

    def __init__(self, grid: GridV6, tables: dict, fold: int, repeats: int = 1):
        self.grid = grid
        self.fold = int(fold)
        self.repeats = int(repeats)
        if tuple(tables["budgets"]) != BUDGETS:
            raise ValueError("Budget table does not match frozen BUDGETS")

        self.support = self._validate_triples(tables[f"fold{fold}_R{repeats}_support"])
        q_cond = np.asarray(tables[f"fold{fold}_query_conditions"], dtype=int)
        if (
            q_cond.ndim != 2
            or q_cond.shape[1] != 2
            or (q_cond < 0).any()
            or (q_cond >= [len(grid.q), len(grid.loads)]).any()
        ):
            raise ValueError("Invalid unified query_conditions table")
        self.query = q_cond  # (M_cond, 2) [q_idx, load_idx]

        _, first_pos = np.unique(self.query[:, 0], return_index=True)
        unique_ordered = self.query[np.sort(first_pos), 0]
        self.configs = unique_ordered
        lut = {int(c): idx for idx, c in enumerate(self.configs)}
        self.indices = np.array([lut[int(q)] for q in self.query[:, 0]], dtype=int)

        if np.intersect1d(np.unique(self.support[:, 0]), self.configs).size > 0:
            raise ValueError("Support and query configurations overlap")

        limits = np.asarray(grid.robot["joint_limits_rad"]["value"], dtype=float)
        coords = grid.q / np.ptp(limits, axis=1)
        if (cdist(coords[self.configs], coords[np.unique(self.support[:, 0])], "chebyshev") <= 0.02).any():
            raise ValueError("Near-configuration Chebyshev separation (0.02) violated")
        self.coordinates = coords[self.configs]

    def _validate_triples(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=int)
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or (rows < 0).any()
            or (rows >= [len(self.grid.q), len(self.grid.loads), NUM_REPEATS_V6]).any()
            or len(rows) == 0
            or len(np.unique(rows, axis=0)) != len(rows)
        ):
            raise ValueError("Invalid support triple index table")
        return rows

    def public_requests(
        self,
        view: str,
        directory: str,
        budgets: tuple[int, ...] = BUDGETS,
    ):
        """Yield leak-free UnifiedRequestV6 objects for each requested support budget."""
        if self.grid.actual is None:
            raise ValueError("EpisodeV6.public_requests requires loaded actual pose observations")
        hidden_load = view in ("native", "no_load")
        robot = Robot.from_public(self.grid.robot_view(view))
        show_flange = view not in ("native", "no_physical") and self.grid.robot.get("nominal_chain", {}).get("mask")

        def make_row(q_i: int, l_i: int) -> Row:
            nom = self.grid.nominal[q_i, l_i].copy()
            return Row(
                self.grid.q[q_i].copy(),
                nom,
                nom if show_flange else None,
                None if hidden_load else np.asarray(self.grid.loads[l_i]).copy(),
                None if hidden_load else self.grid.com[l_i].copy(),
            )

        sup_pool = self.support[:max(budgets)]
        sup_rows = tuple(make_row(int(q), int(l)) for q, l, _ in sup_pool)
        sup_obs = []
        for q, l, k in sup_pool:
            pose = self.grid.actual[int(q), int(l), int(k)]
            rot = None if view == "no_orientation" else pose[:3, :3].copy()
            sup_obs.append(Observation(pose[:3, 3].copy(), rot))

        qry_rows = tuple(make_row(int(q), int(l)) for q, l in self.query)
        base_req = UnifiedRequestV6(
            support_budget=0,
            view=view,
            robot=robot,
            support=(),
            observations=(),
            query=qry_rows,
            indices=self.indices.copy(),
            query_q=self.grid.q[self.configs].copy(),
        )

        for b in budgets:
            order = np.arange(b)
            if hidden_load:
                rng = np.random.default_rng(
                    int.from_bytes(f"{directory}|{self.fold}|b{b}".encode("utf-8"), "little") % (2**63)
                )
                order = rng.permutation(order)
            yield replace(
                base_req,
                support_budget=int(b),
                support=tuple(sup_rows[i] for i in order),
                observations=tuple(sup_obs[i] for i in order),
            )


def _load_verified_catalog(
    dataset_root: Path,
    manifest_path: Path,
    report_dir: Path,
    allowed_roles: dict[str, str],
) -> tuple[dict, dict[str, list[RecordV6]]]:
    fingerprint = _read_json(report_dir / "generation_fingerprint_manifest.json")
    if (
        _sha256(manifest_path) != fingerprint["manifest_sha256"]
        or _read_json(dataset_root / "generation_fingerprint.json") != fingerprint
    ):
        raise ValueError("GER-v6 dataset fingerprint does not match audited manifest")

    manifest = _read_json(manifest_path)
    assets = nominal_assets(manifest)
    expected = {}
    for m in manifest["models"]:
        cluster = str(m.get("cluster", m.get("structure", m["model"])))
        for role, slots in m["installations_by_role"].items():
            for slot in slots:
                expected[(m["signature"], int(slot))] = (m["model"], role, cluster)

    catalog: dict[str, list[RecordV6]] = {target: [] for target in set(allowed_roles.values())}
    seen = set()
    audit_dir = report_dir / "audit"
    summary = _read_json(audit_dir / "production_audit_summary.json")
    parts = sorted(audit_dir.glob("installation_manifest-*.jsonl"))
    index = {item["path"]: item["sha256"] for item in summary["manifest_parts"]}
    if {p.name for p in parts} != index.keys():
        raise ValueError("Incomplete GER-v6 audited installation manifest parts")

    for part in parts:
        if _sha256(part) != index[part.name]:
            raise ValueError(f"Audit manifest checksum mismatch: {part}")
        with part.open(encoding="utf-8") as stream:
            for item in map(json.loads, stream):
                key = (item["fk_signature"], int(item["slot"]))
                exp = expected.get(key)
                if key in seen or exp is None or exp[:2] != (item["model"], item["role"]):
                    raise ValueError(f"Audit record mismatch for {key}")
                seen.add(key)
                if item["status"] != "VERIFIED" or item["role"] not in allowed_roles:
                    continue
                dname = f"{key[0]}.{key[1]}"
                if item["directory"] != dname:
                    raise ValueError(f"Unexpected directory name: {item['directory']}")
                mapped_role = allowed_roles[item["role"]]
                catalog[mapped_role].append(
                    RecordV6(
                        directory=dname,
                        model=item["model"],
                        tier=item.get("tier", ""),
                        cluster=exp[2],
                        role=mapped_role,
                        signature=key[0],
                        shards=item["shards"],
                    )
                )
    return assets, catalog


class ProductionV6:
    """Audited Train & Validation reader for GER-v6 (strictly blocks Test-ID / Test-OOD)."""

    def __init__(
        self,
        root: Path,
        *,
        manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
        report_dir: Path = DEFAULT_REPORT_V6,
        strict_full_counts: bool = True,
    ):
        self.root = Path(root).resolve()
        self.verified: set[Path] = set()
        self.assets, self.catalog = _load_verified_catalog(
            self.root, manifest_path, report_dir, TRAIN_VAL_ROLE_MAP
        )
        if strict_full_counts:
            if len(self.catalog["Train"]) < 7419:
                raise ValueError(f"Expected >=7419 verified Train records, got {len(self.catalog['Train'])}")
            if len(self.catalog["Validation"]) != 2120:
                raise ValueError(f"Expected 2120 verified Validation records, got {len(self.catalog['Validation'])}")
        self.allowed = {r.directory: r for rows in self.catalog.values() for r in rows}

    def records(self, role: str) -> list[RecordV6]:
        if role not in self.catalog:
            raise KeyError(f"ProductionV6 only exposes Train/Validation, got {role!r}")
        return self.catalog[role]

    def _path(self, record: RecordV6, filename: str) -> Path:
        if self.allowed.get(record.directory) != record or filename not in record.shards:
            raise PermissionError(f"Unauthorized shard access: {record.directory}/{filename}")
        path = self.root / record.directory / filename
        if path.resolve() != path or self.root not in path.resolve().parents:
            raise PermissionError("Dataset path substitution detected")
        if path not in self.verified:
            if _sha256(path) != record.shards[filename]:
                raise ValueError(f"Shard hash mismatch: {path}")
            self.verified.add(path)
        return path

    def grid(self, record: RecordV6, *, observations: bool = False) -> GridV6:
        with np.load(self._path(record, "observations.npz"), allow_pickle=False) as src:
            grid = GridV6(
                src["q_rad"],
                src["nominal_m"],
                src["payload_kg"],
                src["payload_com_m"],
                self.assets[record.signature],
                src["pose_m"] if observations else None,
            )
        if grid.q.shape != (400, 6) or len(grid.loads) != NUM_LOADS_V6:
            raise ValueError("Unexpected GER-v6 grid dimensions")
        return grid

    def train_labels(self, record: RecordV6) -> dict[str, np.ndarray]:
        if record.role != "Train":
            raise ValueError("train_labels() is restricted to Train records")
        with np.load(self._path(record, "truth.npz"), allow_pickle=False) as src:
            return {k: src[k] for k in ("G", "E", "R", "R_mean", "R_chol", "total")}

    def validation_labels(self, record: RecordV6) -> dict[str, np.ndarray]:
        if record.role != "Validation":
            raise ValueError("validation_labels() is restricted to Validation records")
        with np.load(self._path(record, "truth.npz"), allow_pickle=False) as src:
            return {k: src[k] for k in ("G", "E", "R", "R_mean", "R_chol", "total")}

    def episodes(self, record: RecordV6, grid: GridV6, repeats: int = 1) -> tuple[EpisodeV6, EpisodeV6]:
        with np.load(self._path(record, "episodes.npz"), allow_pickle=False) as src:
            return tuple(EpisodeV6(grid, src, fold, repeats=repeats) for fold in (0, 1))


class ReadOnlyTestDatasetV6:
    """Strictly separated read-only Test-ID / Test-OOD reader for finalized GER-v6 models."""

    def __init__(
        self,
        root: Path,
        *,
        manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
        report_dir: Path = DEFAULT_REPORT_V6,
        strict_full_counts: bool = True,
    ):
        self.root = Path(root).resolve()
        self.verified: set[Path] = set()
        self.assets, self.catalog = _load_verified_catalog(
            self.root, manifest_path, report_dir, {"Test-ID": "Test-ID", "Test-OOD": "Test-OOD"}
        )
        if strict_full_counts:
            if len(self.catalog["Test-ID"]) != 1060:
                raise ValueError(f"Expected 1060 Test-ID records, got {len(self.catalog['Test-ID'])}")
            if len(self.catalog["Test-OOD"]) < 2399:
                raise ValueError(f"Expected >=2399 Test-OOD records, got {len(self.catalog['Test-OOD'])}")
        self.allowed = {r.directory: r for rows in self.catalog.values() for r in rows}

    def records(self, role: str) -> list[RecordV6]:
        if role not in self.catalog:
            raise KeyError(f"ReadOnlyTestDatasetV6 only serves Test-ID/Test-OOD, got {role!r}")
        return self.catalog[role]

    def _path(self, record: RecordV6, filename: str) -> Path:
        if self.allowed.get(record.directory) != record or filename not in record.shards:
            raise PermissionError("Unauthorized test shard access")
        path = self.root / record.directory / filename
        if path.resolve() != path or self.root not in path.resolve().parents:
            raise PermissionError("Dataset path substitution detected")
        if path not in self.verified:
            if _sha256(path) != record.shards[filename]:
                raise ValueError(f"Shard hash mismatch: {path}")
            self.verified.add(path)
        return path

    def grid(self, record: RecordV6) -> GridV6:
        with np.load(self._path(record, "observations.npz"), allow_pickle=False) as src:
            grid = GridV6(
                src["q_rad"],
                src["nominal_m"],
                src["payload_kg"],
                src["payload_com_m"],
                self.assets[record.signature],
                src["pose_m"],
            )
        if grid.q.shape != (400, 6) or len(grid.loads) != NUM_LOADS_V6:
            raise ValueError("Unexpected GER-v6 test grid dimensions")
        return grid

    def episodes(self, record: RecordV6, grid: GridV6, repeats: int = 1) -> tuple[EpisodeV6, EpisodeV6]:
        with np.load(self._path(record, "episodes.npz"), allow_pickle=False) as src:
            return tuple(EpisodeV6(grid, src, fold, repeats=repeats) for fold in (0, 1))

    def test_labels(self, record: RecordV6) -> dict[str, np.ndarray]:
        with np.load(self._path(record, "truth.npz"), allow_pickle=False) as src:
            return {k: src[k] for k in ("G", "E", "R", "R_mean", "R_chol", "total")}


def compute_train_reference_v6(data: ProductionV6, compute_cuts: bool = True) -> dict:
    """Compute model-stratified Train normalization scales strictly from Train records."""
    records = data.records("Train")
    if not records:
        raise ValueError("Train records cannot be empty")
    by_model: dict[str, list[np.ndarray]] = {}
    distances = np.empty((len(records), 400 * 399 // 2), dtype=float) if compute_cuts else None

    for idx, rec in enumerate(records):
        truth = data.train_labels(rec)
        g = truth["G"]       # (400, 8, 6)
        e = truth["E"]       # (400, 8, 6)
        r = truth["R"]       # (400, 8, 3, 6)
        moments = np.r_[
            (g ** 2).mean(axis=(0, 1)),
            (e ** 2).mean(axis=(0, 1)),
            (r ** 2).mean(axis=(0, 1, 2)),
        ]  # (18,)
        by_model.setdefault(rec.model, []).append(moments)
        if distances is not None:
            grid = data.grid(rec, observations=False)
            span = np.ptp(grid.robot["joint_limits_rad"]["value"], axis=1)
            distances[idx] = pdist(grid.q / span)

    pooled = np.mean([np.mean(rows, axis=0) for rows in by_model.values()], axis=0)
    if not np.isfinite(pooled).all() or np.any(pooled <= 0):
        raise ValueError("Invalid pooled Train variance scales")
    scales_3d = np.sqrt(pooled.reshape(6, 3).sum(axis=1))
    cuts = (
        np.quantile(distances, [1.0 / 3.0, 2.0 / 3.0], overwrite_input=True).tolist()
        if distances is not None
        else [0.45, 0.75]
    )
    return {
        "ge": scales_3d[:4].tolist(),
        "r": scales_3d[4:].tolist(),
        "axis": np.sqrt(pooled[12:]).tolist(),
        "ge_axis": np.sqrt(pooled[:12]).tolist(),
        "cuts": cuts,
    }
