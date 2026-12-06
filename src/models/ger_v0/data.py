"""Read-only adapters from audited production shards to the public episode schema."""
import json
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from .public import BUDGETS, Robot, row_features

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/ger_v5_3_2_formal_repeat_shared_cb0c5719"
ROLE = {"Train": "Train", "Validation-Selection": "Validation",
        "Validation-Calibration": "Validation"}
VIEWS = ("full", "no_physical", "no_load", "no_orientation", "native")


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def visible(value):
    return {"mask": value is not None, "value": None if value is None else np.asarray(value).tolist()}


def nominal_assets(manifest):
    # Reuse the production's pinned nominal-asset resolution, without constructing a
    # production Runtime or installation: those also carry hidden G/E/R parameters.
    docs = ROOT / "docs"
    search = [str(docs / name) for name in ("geu_v5", "geu_v5_2", "geu_v5_2_1")]
    original_path = sys.path[:]
    sys.path[:0] = search
    try:
        from field_cases import models
        from asset_catalog import compile_chain
        from geu_v5.installation import TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M
        from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass
        from payload_supplement import candidate_rating

        by_signature = {group["signature"]: (group, asset) for group, asset in models()}
        with (docs / "geu_v5_1/stage_mass.jsonl").open(encoding="utf-8") as stream:
            stage = {item["path"]: item for item in map(json.loads, stream)}
        result = {}
        for row in manifest["models"]:
            signature = row["signature"]
            group, asset = by_signature[signature]
            if group["path"] != row["path"] or asset["label"] != row["model"]:
                raise ValueError("Frozen representative does not match nominal asset")
            chain = compile_chain(asset)
            links, terms = inspect_mass(asset, stage[group["path"]])
            require_complete_mass(links, terms)
            tool = flange_point("v0-production-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
            mass, com = aggregate_mass([*terms, tool])
            result[signature] = {
                "nominal_chain": {"mask": True, "value": {
                    "joint_pre_m": chain["before"].tolist(),
                    "joint_post_m": chain["after"].tolist(),
                    "joint_axis_local": chain["axes"].tolist(),
                    "link6_to_flange_m": chain["flange"].tolist(),
                }},
                "joint_limits_rad": visible(np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=float))),
                "link_mass_kg": visible(mass),
                "link_com_body_m": visible(com),
                "payload_rating_kg": visible(candidate_rating(asset, group, stage[group["path"]])),
            }
        return result
    finally:
        # Some legacy helpers prepend their own import paths as part of import.
        sys.path[:] = original_path


@dataclass(frozen=True)
class Record:
    directory: str
    model: str  # offline grouping only
    role: str
    signature: str
    shards: dict


class Production:
    """Only audited Train and Validation records can be opened by this reader."""

    def __init__(self, root):
        self.root = root.resolve()
        self.verified = set()
        manifest_path = ROOT / "configs/split_manifest_v531.json"
        self.fingerprint = json_read(REPORT / "generation_fingerprint_manifest.json")
        if (digest(manifest_path) != self.fingerprint["manifest_sha256"] or
                json_read(self.root / "generation_fingerprint.json") != self.fingerprint):
            raise ValueError("Dataset identity does not match the frozen production manifest")
        manifest = json_read(manifest_path)
        self.assets = nominal_assets(manifest)
        expected = {}
        for model in manifest["models"]:
            for role, slots in model["installations_by_role"].items():
                for slot in slots:
                    expected[(model["signature"], slot)] = (model["model"], role)
        self.catalog = {"Train": [], "Validation": []}
        seen = set()
        audit = REPORT / "audit"
        summary = json_read(audit / "production_audit_summary.json")
        parts = sorted(audit.glob("installation_manifest-*.jsonl"))
        index = {item["path"]: item["sha256"] for item in summary["manifest_parts"]}
        if {part.name for part in parts} != index.keys():
            raise ValueError("Incomplete audited installation inventory")
        for part in parts:
            if digest(part) != index[part.name]:
                raise ValueError("Audit index partition hash mismatch")
            with part.open(encoding="utf-8") as stream:
                for item in map(json.loads, stream):
                    key = item["fk_signature"], item["slot"]
                    if key in seen or expected.get(key) != (item["model"], item["role"]):
                        raise ValueError("Audit record differs from frozen installation role")
                    seen.add(key)
                    if item["status"] != "VERIFIED" or item["role"] not in ROLE:
                        continue
                    directory = "%s.%d" % key
                    if item["directory"] != directory:
                        raise ValueError("Invalid audited installation directory")
                    role = ROLE[item["role"]]
                    self.catalog[role].append(Record(directory, item["model"], role, key[0], item["shards"]))
        if seen != expected.keys() or len(self.catalog["Train"]) != 7419:
            raise ValueError("Unexpected Train inventory")
        if len(self.catalog["Validation"]) != 2120:
            raise ValueError("Unexpected combined Validation inventory")

        self.allowed = {r.directory: r for rows in self.catalog.values() for r in rows}

    def records(self, role):
        if role not in ROLE.values():
            print(f"Denied dataset role: {role}", file=sys.stderr)
            raise KeyError(role)
        return self.catalog[role]

    def _path(self, record, filename):
        if self.allowed.get(record.directory) != record or filename not in record.shards:
            print(f"Denied unaudited shard: {record.directory}/{filename}", file=sys.stderr)
            raise PermissionError("Only audited Train and Validation shards allowed")
        path = self.root / record.directory / filename
        if path.resolve() != path:
            raise PermissionError("Dataset path substitution")
        if self.root not in path.resolve().parents:
            raise ValueError("Shard path outside dataset")
        if path not in self.verified:
            if digest(path) != record.shards[filename]:
                raise ValueError(f"Audited shard hash differs: {path}")
            self.verified.add(path)
        return path

    def grid(self, record, *, observations=False):
        if record.role not in ("Train", "Validation") or (observations and record.role != "Validation"):
            raise ValueError("Reader does not expose this data role")
        with np.load(self._path(record, "observations.npz"), allow_pickle=False) as source:
            grid = Grid(source["q_rad"], source["nominal_m"], source["payload_kg"],
                        source["payload_com_m"], self.assets[record.signature],
                        source["pose_m"] if observations else None)
        if grid.q.shape != (400, 6) or len(grid.loads) != 6:
            raise ValueError("Unexpected frozen grid shape")
        return grid

    def train_labels(self, record):
        if record.role != "Train":
            raise ValueError("Only Train provides fitting labels")
        with np.load(self._path(record, "truth.npz"), allow_pickle=False) as source:
            return np.concatenate((source["G"], source["E"]), axis=-1), source["R"]

    def validation_labels(self, record):
        if record.role != "Validation":
            raise ValueError("Only Validation provides selection labels")
        with np.load(self._path(record, "truth.npz"), allow_pickle=False) as source:
            return {name: source[name] for name in ("G", "E", "R", "total")}

    def episodes(self, record, grid):
        if record.role != "Validation":
            raise ValueError("Early runs must use the combined Validation split")
        with np.load(self._path(record, "episodes.npz"), allow_pickle=False) as source:
            return tuple(Episode(grid, source, fold) for fold in (0, 1))


@dataclass(frozen=True)
class Grid:
    q: np.ndarray
    nominal: np.ndarray
    loads: np.ndarray
    com: np.ndarray
    robot: dict
    actual: np.ndarray | None = None

    def robot_view(self, view):
        if view not in VIEWS:
            raise ValueError("Unrecognized visibility view")
        if view == "native":
            return {}
        if view == "no_physical":
            return {name: field for name, field in self.robot.items() if name == "payload_rating_kg"}
        if view == "no_load":
            return {name: field for name, field in self.robot.items() if name != "payload_rating_kg"}
        return self.robot

    def public_row(self, q, load, view, repeat):
        show_load = view not in ("no_load", "native")
        # Production T00 is the nominal rigid flange FK (same pose); do not infer
        # a generic TCP-to-flange transform for any other source.
        show_flange = view not in ("native", "no_physical") and self.robot.get("nominal_chain", {}).get("mask")
        nominal = self.nominal[q, load]
        return {"q_cmd_rad": self.q[q].tolist(), "nominal_tcp_pose_m": nominal.tolist(),
                "nominal_flange_pose_m": visible(nominal if show_flange else None),
                "payload_mass_kg": visible(self.loads[load] if show_load else None),
                "payload_com_flange_m": visible(self.com[load] if show_load else None),
                "episode_sweep": int(repeat)}

    def feature_rows(self, view):
        robot = Robot.from_public(self.robot_view(view))
        # The rotation visibility changes the support likelihood, not the G/E features.
        count, loads = self.nominal.shape[:2]
        nominal = self.nominal.reshape(-1, 4, 4)
        flange = (nominal if view not in ("native", "no_physical") and
                  self.robot.get("nominal_chain", {}).get("mask") else np.full_like(nominal, np.nan))
        mass = np.tile(self.loads, count)
        com = np.tile(self.com, (count, 1))
        if view in ("native", "no_load"):
            mass.fill(np.nan)
            com.fill(np.nan)
        return row_features(robot, np.repeat(self.q, loads, axis=0), nominal, flange, mass, com)


class Episode:
    def __init__(self, grid, tables, fold):
        self.grid = grid
        self.fold = fold
        if tuple(tables["budgets"]) != BUDGETS:
            raise ValueError("Budget table is not frozen")
        self.support = self._indices(tables[f"fold{fold}_R1_support"])
        a = self._indices(tables[f"fold{fold}_R1_query"])
        b = self._indices(tables[f"fold{fold}_R2_query"])
        self.query = a[:, :2]
        if (np.any(self.support[:, 2] != 0) or np.any(a[:, 2] != 0) or
                not np.array_equal(a[:, :2], b[b[:, 2] == 1, :2])):
            raise ValueError("A and B must have identical first-repeat support and query conditions")
        other = self._indices(tables[f"fold{1-fold}_R1_query"])
        if not set(map(tuple, self.support)).issubset(set(map(tuple, other))):
            raise ValueError("Support lies outside the frozen support side")
        self.configs, self.indices = np.unique(a[:, 0], return_inverse=True)
        # Renumber by first appearance, even when a synthetic fixture is permuted.
        _, first = np.unique(a[:, 0], return_index=True)
        order = np.argsort(first)
        self.configs = self.configs[order]
        self.indices = np.argsort(order)[self.indices]
        limits = np.asarray(grid.robot["joint_limits_rad"]["value"])
        coordinates = grid.q / np.ptp(limits, axis=1)
        if (cdist(coordinates[self.configs], coordinates[np.unique(self.support[:, 0])],
                  "chebyshev") <= .02).any():
            raise ValueError("Frozen near-configuration separation violated")
        self.coordinates = coordinates[self.configs]

    def _indices(self, rows):
        if (rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iu"
                or (rows < 0).any() or (rows >= [len(self.grid.q), len(self.grid.loads), 3]).any()
                or len(rows) == 0 or len(np.unique(rows, axis=0)) != len(rows)):
            raise ValueError("Invalid indexed episode")
        return rows

    def request(self, budget, task, view):
        if task not in ("A", "B") or budget not in BUDGETS or budget > len(self.support):
            raise ValueError("Unsupported episode selection")
        support = []
        for q, load, repeat in self.support[:budget]:
            row = self.grid.public_row(q, load, view, repeat)
            measured = self.grid.actual[q, load, repeat]
            row["obs_tcp_position_m"] = visible(measured[:3, 3])
            row["obs_tcp_rotation"] = visible(None if view == "no_orientation" else measured[:3, :3])
            support.append(row)
        query = [dict(self.grid.public_row(q, load, view, task == "B"), config_index=int(index))
                 for (q, load), index in zip(self.query, self.indices, strict=True)]
        return {"r_task": task, "support_budget": budget, "robot_nominal": self.grid.robot_view(view),
                "support": support, "query": query}
