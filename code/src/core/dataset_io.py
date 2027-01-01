"""V11 经 SHA-256 哈希审计的虚拟数据集基础读取器（严格角色隔离）。

提供：
- `ProductionDatasetBase`：仅暴露 `Train` 与 `Validation` 分片；
- `ReadOnlyTestDatasetBase`：仅暴露 `Test-ID` 与 `Test-OOD` 分片。
兼容扁平审计目录（`datasets/virtual/audit/` 直接含指纹与清单）及嵌套子目录（`report_dir/audit/`）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .assets import DEFAULT_MANIFEST_V11_PATH, nominal_assets
from .types import EpisodeV11, GridV11, RecordV11, digest_file, read_json

TRAIN_VAL_ROLE_MAP = {
    "Train": "Train",
    "Validation-Selection": "Validation",
    "Validation-Calibration": "Validation",
}

TEST_ROLE_MAP = {
    "Test-ID": "Test-ID",
    "Test-OOD": "Test-OOD",
}


def _resolve_audit_paths(report_dir: Path) -> tuple[Path, Path]:
    """解析指纹文件路径与审计清单目录（兼容扁平目录与 report_dir/audit 嵌套目录）。"""
    report_dir = Path(report_dir)
    fp_path = report_dir / "generation_fingerprint_manifest.json"
    nested = report_dir / "audit"
    if (nested / "production_audit_summary.json").exists():
        return fp_path, nested
    if (report_dir / "production_audit_summary.json").exists():
        return fp_path, report_dir
    return fp_path, nested


def _load_verified_catalog(
    dataset_root: Path,
    manifest_path: Path,
    report_dir: Path,
    allowed_roles: dict[str, str],
) -> tuple[dict, dict[str, list[RecordV11]]]:
    fp_path, audit_dir = _resolve_audit_paths(report_dir)
    fingerprint = read_json(fp_path)
    if (
        digest_file(manifest_path) != fingerprint["manifest_sha256"]
        or read_json(dataset_root / "generation_fingerprint.json") != fingerprint
    ):
        raise ValueError("GER-v11 dataset fingerprint does not match audited manifest")

    manifest = read_json(manifest_path)
    assets = nominal_assets(manifest)
    expected = {}
    for m in manifest["models"]:
        cluster = str(m.get("cluster", m.get("structure", m["model"])))
        for role, slots in m["installations_by_role"].items():
            for slot in slots:
                expected[(m["signature"], int(slot))] = (m["model"], role, cluster)

    catalog: dict[str, list[RecordV11]] = {target: [] for target in set(allowed_roles.values())}
    seen = set()
    summary = read_json(audit_dir / "production_audit_summary.json")
    parts = sorted(audit_dir.glob("installation_manifest-*.jsonl"))
    index = {item["path"]: item["sha256"] for item in summary["manifest_parts"]}
    if {p.name for p in parts} != index.keys():
        raise ValueError("Incomplete GER-v11 audited installation manifest parts")

    for part in parts:
        if digest_file(part) != index[part.name]:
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
                    RecordV11(
                        directory=dname,
                        model=item["model"],
                        tier=item.get("tier", ""),
                        cluster=exp[2],
                        role=mapped_role,
                        signature=key[0],
                        shards=item["shards"],
                        sampling_regime=str(item.get("sampling_regime", "full_workspace")),
                    )
                )
    return assets, catalog


class ProductionDatasetBase:
    """经 SHA-256 哈希审计的训练/验证集读取器（严格禁止访问 Test-ID / Test-OOD）。"""

    def __init__(
        self,
        dataset_root: Path,
        *,
        manifest_path: Path = DEFAULT_MANIFEST_V11_PATH,
        report_dir: Path,
    ):
        self.root = Path(dataset_root).resolve()
        self.assets, self._catalog = _load_verified_catalog(
            self.root, Path(manifest_path), Path(report_dir), TRAIN_VAL_ROLE_MAP
        )

    def records(self, role: str) -> list[RecordV11]:
        if role not in ("Train", "Validation"):
            raise PermissionError(f"ProductionDatasetBase forbids access to split {role!r}")
        return list(self._catalog[role])

    def grid(self, rec: RecordV11, *, observations: bool = True) -> GridV11:
        d = self.root / rec.directory
        if digest_file(d / "observations.npz") != rec.shards["observations.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'observations.npz'}")
        with np.load(d / "observations.npz", allow_pickle=False) as pub:
            return GridV11(
                q=pub["q_rad"].astype(np.float64),
                nominal=pub["nominal_m"].astype(np.float64),
                loads=pub["payload_kg"].astype(np.float64),
                com=pub["payload_com_m"].astype(np.float64),
                robot=self.assets[rec.signature],
                actual=pub["pose_m"].astype(np.float64) if observations else None,
            )

    def episodes(self, rec: RecordV11, grid: GridV11, *, repeats: int = 1) -> tuple[EpisodeV11, EpisodeV11]:
        d = self.root / rec.directory
        if digest_file(d / "episodes.npz") != rec.shards["episodes.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'episodes.npz'}")
        with np.load(d / "episodes.npz", allow_pickle=False) as tables:
            t_dict = {k: tables[k] for k in tables.files}
        return (EpisodeV11(grid, t_dict, 0, repeats=repeats), EpisodeV11(grid, t_dict, 1, repeats=repeats))

    def _load_truth(self, rec: RecordV11) -> dict[str, np.ndarray]:
        d = self.root / rec.directory
        if digest_file(d / "truth.npz") != rec.shards["truth.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'truth.npz'}")
        with np.load(d / "truth.npz", allow_pickle=False) as tr:
            return {k: tr[k].astype(np.float64) for k in tr.files}

    def train_labels(self, rec: RecordV11) -> dict[str, np.ndarray]:
        if rec.role != "Train":
            raise PermissionError("train_labels only allowed on Train split")
        return self._load_truth(rec)

    def validation_labels(self, rec: RecordV11) -> dict[str, np.ndarray]:
        if rec.role != "Validation":
            raise PermissionError("validation_labels only allowed on Validation split")
        return self._load_truth(rec)


class ReadOnlyTestDatasetBase:
    """严格隔离的只读测试读取器（仅暴露 Test-ID 与 Test-OOD）。"""

    def __init__(
        self,
        dataset_root: Path,
        *,
        manifest_path: Path = DEFAULT_MANIFEST_V11_PATH,
        report_dir: Path,
    ):
        self.root = Path(dataset_root).resolve()
        self.assets, self._catalog = _load_verified_catalog(
            self.root, Path(manifest_path), Path(report_dir), TEST_ROLE_MAP
        )

    def records(self, role: str) -> list[RecordV11]:
        if role not in ("Test-ID", "Test-OOD"):
            raise PermissionError(f"ReadOnlyTestDatasetBase only exposes Test-ID/Test-OOD, got {role!r}")
        return list(self._catalog[role])

    def grid(self, rec: RecordV11) -> GridV11:
        d = self.root / rec.directory
        if digest_file(d / "observations.npz") != rec.shards["observations.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'observations.npz'}")
        with np.load(d / "observations.npz", allow_pickle=False) as pub:
            return GridV11(
                q=pub["q_rad"].astype(np.float64),
                nominal=pub["nominal_m"].astype(np.float64),
                loads=pub["payload_kg"].astype(np.float64),
                com=pub["payload_com_m"].astype(np.float64),
                robot=self.assets[rec.signature],
                actual=pub["pose_m"].astype(np.float64),
            )

    def episodes(self, rec: RecordV11, grid: GridV11, *, repeats: int = 1) -> tuple[EpisodeV11, EpisodeV11]:
        d = self.root / rec.directory
        if digest_file(d / "episodes.npz") != rec.shards["episodes.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'episodes.npz'}")
        with np.load(d / "episodes.npz", allow_pickle=False) as tables:
            t_dict = {k: tables[k] for k in tables.files}
        return (EpisodeV11(grid, t_dict, 0, repeats=repeats), EpisodeV11(grid, t_dict, 1, repeats=repeats))

    def test_labels(self, rec: RecordV11) -> dict[str, np.ndarray]:
        if rec.role not in ("Test-ID", "Test-OOD"):
            raise PermissionError("Invalid test record role")
        d = self.root / rec.directory
        if digest_file(d / "truth.npz") != rec.shards["truth.npz"]:
            raise ValueError(f"Checksum mismatch: {d / 'truth.npz'}")
        with np.load(d / "truth.npz", allow_pickle=False) as tr:
            return {k: tr[k].astype(np.float64) for k in tr.files}
