"""Frozen panels. Installation identity never enters a model request."""
from collections import defaultdict
from hashlib import sha256

from src.models.ger_v0.data import ROOT, json_read


def slot(record):
    signature, number = record.directory.rsplit(".", 1)
    if signature != record.signature:
        raise ValueError("Installation signature mismatch")
    return int(number)


def panel_key(record):
    value = f"731|{record.signature}|{slot(record)}"
    return sha256(value.encode()).digest(), slot(record)


def panels(data, *, pilot=False):
    protocol = json_read(ROOT / "configs/deep_learning_competition/protocol.json")
    size = protocol["pilot" if pilot else "formal_probe"]
    if size % 53 or not 0 < size <= 848:
        raise ValueError("Expected equal strata nested in the frozen Train probe")
    slots = {}
    for model in json_read(ROOT / "configs/split_manifest_v531.json")["models"]:
        for role, numbers in model["installations_by_role"].items():
            if role in ("Train", "Validation-Selection", "Validation-Calibration"):
                for number in numbers:
                    slots[model["signature"], number] = role
    groups = defaultdict(list)
    for role in ("Train", "Validation"):
        for record in data.records(role):
            source = slots[record.signature, slot(record)]
            if record.role != role or source.split("-")[0] != role:
                raise ValueError("Wrong panel role")
            groups[record.signature, source].append(record)
    train, monitor = [], []
    for (_, role), rows in sorted(groups.items()):
        count = size // 53 if role == "Train" else 4
        if len(rows) < count:
            raise ValueError("Panel stratum incomplete")
        (train if role == "Train" else monitor).extend(sorted(rows, key=panel_key)[:count])
    if len(train) != size or len(monitor) != 424:
        raise ValueError("Frozen panel size mismatch")
    return train, monitor


def partition(records, fold):
    if fold not in (-1, 0, 1, 2) or any(r.role != "Train" for r in records):
        raise ValueError("Expected a Train-only model or shadow")
    ordered = sorted(records, key=lambda r: (r.signature, panel_key(r)))
    if len({r.directory for r in ordered}) != len(ordered):
        raise ValueError("Duplicate training installation")
    train, held = [], []
    for index, record in enumerate(ordered):
        (held if index % 3 == fold else train).append(record)
    return train, held


class FitScope:
    """Restrict every preprocessing read to this network's fitting complement."""

    def __init__(self, source, train):
        self.source = source
        self.train = tuple(train)
        self.by_key = {r.directory: r for r in train}
        if any(r.role != "Train" for r in train):
            raise ValueError("Unexpected fit role")

    def records(self, role):
        if role != "Train":
            raise ValueError("Only training records available")
        return self.train

    def check(self, record):
        if self.by_key.get(record.directory) is not record:
            raise ValueError("Record outside fit complement")

    def grid(self, record):
        self.check(record)
        return self.source.grid(record)

    def train_labels(self, record):
        self.check(record)
        return self.source.train_labels(record)

    def _path(self, record, filename):
        self.check(record)
        return self.source._path(record, filename)
