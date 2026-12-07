"""Decision rules from the frozen training protocol, sections 4 and 5."""
from dataclasses import dataclass, field
from itertools import combinations
import re

import numpy as np
from scipy.sparse.csgraph import connected_components

from .evaluation_report import weights
from .metrics import SQUARED


@dataclass(frozen=True)
class Candidate:
    key: str
    epoch: int
    panels: list
    params: int = 0
    latency: float = 0.
    # Additional V2 cells: same seed order, all five anchors pooled per installation.
    protection: dict = field(default_factory=dict)


def _validate(panel, baseline, n, budget_count=13):
    ids, models = panel["ids"], panel["models"]
    if (len(ids) != n or len(np.unique(ids)) != n or not np.array_equal(ids, baseline["ids"])
            or not np.array_equal(models, baseline["models"])
            or not np.array_equal(np.unique(models, return_counts=True)[1], np.full(53, n // 53))):
        raise ValueError("Expected identical, complete, model-stratified panels")
    core = panel["core"]
    if (core.shape != (n, budget_count, 14) or not np.isfinite(core).all()
            or np.any(core[..., SQUARED] < 0)):
        raise ValueError("Invalid core Validation statistics")


def coordinates(core, w):
    """Primary 14, then 182 guards in budget-major order. NLLs stay signed."""
    core = np.asarray(core)
    w = np.atleast_2d(w)
    pooled = (w @ core.reshape(len(core), -1)).reshape(-1, core.shape[1], 14)
    values = (pooled if core.shape[1] == 1 else
              np.concatenate((pooled.mean(1, keepdims=True), pooled), axis=1))
    values[..., SQUARED] = np.sqrt(values[..., SQUARED])
    return values.reshape(len(w), -1)


def _aggregate(candidate, w, baseline, include_es=False, *, budget_count=13):
    if len(candidate.panels) not in (1, 3):
        raise ValueError("Expected one diagnostic/deterministic or three formal seeds")
    parts = []
    for name in [None, *sorted(candidate.protection)]:
        group = candidate.panels if name is None else candidate.protection[name]
        if len(group) != len(candidate.panels):
            raise ValueError("V2 has incomplete seeds")
        estimate = None
        for panel in group:
            _validate(panel, baseline, 2120, budget_count)
            values = coordinates(panel["core"], w)
            if estimate is None:
                estimate = values
            else:
                estimate += values
        parts.append((estimate if name is None else estimate[:, 14:]) / len(group))
    if include_es:
        es = np.stack([p["system_es"] for p in candidate.panels])
        if es.shape[1:] != (2120, 13) or not np.isfinite(es).all():
            raise ValueError("Missing system ES")
        parts.append((w @ es.mean((0, 2)))[:, None])
    return np.column_stack(parts)


def paired(delta):
    """Simultaneous studentized band for one fixed pair and marginal intervals."""
    point, draws = delta[0], delta[1:]
    spread = draws.std(axis=0, ddof=1)
    spread[np.ptp(draws, axis=0) == 0] = 0.
    centered = np.divide(draws - point, spread, out=np.zeros_like(draws), where=spread > 0)
    q = np.quantile(np.abs(centered).max(axis=1), .95)
    lower, upper = point - q*spread, point + q*spread
    return dict(delta=point.tolist(), ci=np.quantile(draws, [.025, .975], axis=0).tolist(),
                lower=lower.tolist(), upper=upper.tolist())


def _front(scores):
    dominated = np.all(scores[:, None] <= scores[None, :], axis=2)
    dominated &= np.any(scores[:, None] < scores[None, :], axis=2)
    return np.flatnonzero(~dominated.any(axis=0))


def retain(candidates, mode="epoch", *, cache=None, budget_count=13):
    """Return JSON-compatible pair evidence, empirical front and protected choices.

    A cache belongs to one immutable trial only. Candidate keys identify distinct
    scored checkpoints; bootstrap weights are shared across candidates and seeds.
    """
    if mode not in ("epoch", "configuration", "architecture") or not candidates:
        raise ValueError("Unknown decision or empty candidates")
    keys = [c.key for c in candidates]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate checkpoint key")
    if mode == "configuration" and len({c.epoch for c in candidates}) > 1:
        raise ValueError("Configuration comparisons require the same endpoint")
    if mode != "architecture" and len({len(c.panels) for c in candidates}) > 1:
        raise ValueError("Unpaired seed counts")
    if any(c.protection.keys() != candidates[0].protection.keys() for c in candidates):
        raise ValueError("V2 panels differ")
    if cache is None:
        cache = {}
    baseline = candidates[0].panels[0]
    _validate(baseline, baseline, 2120, budget_count)
    w = weights(baseline["models"], 731)
    for c in candidates:
        if c.key not in cache:
            cache[c.key] = _aggregate(c, w, baseline, budget_count=budget_count)
    point = np.stack([cache[k][0] for k in keys])
    raw = [keys[i] for i in _front(point[:, :14])]
    n = len(keys)
    gain = np.zeros((n, n), dtype=bool)
    direction = np.zeros_like(gain)
    pairs = []
    for i, j in combinations(range(n), 2):
        a, b = keys[i], keys[j]
        pair = paired(cache[a] - cache[b])
        low, high = np.asarray(pair["lower"]), np.asarray(pair["upper"])
        gain[i, j], gain[j, i] = np.any(high[:14] < 0), np.any(low[:14] > 0)
        direction[i, j], direction[j, i] = np.any(high < 0), np.any(low > 0)
        pairs.append(dict(a=a, b=b, **pair))
    edges = gain & ~direction.T
    count, group = connected_components(edges, directed=True, connection="strong")
    incoming = np.zeros(count, dtype=bool)
    source, target = np.nonzero(edges)
    incoming[group[target[group[source] != group[target]]]] = True
    surviving = np.flatnonzero(~incoming[group])
    sizes = np.bincount(group)
    if mode == "architecture":
        kept = surviving.tolist()
    else:
        def priority(i):
            c = candidates[i]
            if mode == "epoch":
                return c.epoch, c.key
            return c.params, c.latency, c.key
        kept = []
        for i in sorted(surviving, key=priority):
            tradeoff = np.any(direction[i, surviving] & direction[surviving, i])
            indistinct = any(not direction[i, j] and not direction[j, i] for j in kept)
            if sizes[group[i]] > 1 or tradeoff or not indistinct:
                kept.append(i)
    return dict(raw=raw, keep=[keys[i] for i in kept], pairs=pairs,
                scores=dict(zip(keys, point.tolist(), strict=True)),
                gains={key: [keys[j] for j in np.flatnonzero(gain[i])] for i, key in enumerate(keys)},
                cycles=[[keys[i] for i in np.flatnonzero(group == g)]
                        for g in range(count) if sizes[g] > 1])


def shortlist(candidates, limit):
    """Do not discard a tradeoff to meet a configuration quota."""
    if not 1 <= limit <= len(candidates):
        raise ValueError("Invalid search quota")
    selected, evidence = [], []
    pending = list(candidates)
    while len(selected) < limit:
        stage = retain(pending, "configuration")
        evidence.append(stage)
        if len(selected) + len(stage["keep"]) > limit:
            return dict(selected=selected, review=stage["keep"], evidence=evidence)
        selected.extend(stage["keep"])
        pending = [c for c in pending if c.key not in selected]
    return dict(selected=selected, review=[], evidence=evidence)


def f_gate(f, e, kl, loading):
    if f.epoch != e.epoch or len(f.panels) != len(e.panels):
        raise ValueError("F and E must match")
    trajectory = np.asarray([kl, loading])
    if trajectory.shape != (2, 3) or not np.isfinite(trajectory).all():
        raise ValueError("Need the last three KL and loading measurements")
    inactive = bool(np.all(trajectory < .001))
    baseline = f.panels[0]
    w = weights(baseline["models"], 731)
    diff = paired(_aggregate(f, w, baseline, True) - _aggregate(e, w, baseline, True))
    improved = min(*diff["upper"][:4], diff["upper"][-1]) < 0
    harmed = max(diff["lower"][:-1]) > 0
    return dict(promote=improved and not harmed and not inactive, require_F7=inactive,
                improved=improved, harmed=harmed, evidence=diff)


class Monitor:
    """Sequential three-seed trainer. A pending full event blocks further decisions."""

    def __init__(self, *, phase1=False, minimum_epochs=15):
        self.minimum_epochs = minimum_epochs
        self.seed_count = 1 if phase1 else 3
        self.budget_count = 1 if phase1 else 13
        self.last = 0
        self.pending = None
        self.reference = None
        self.previous = np.zeros(14, dtype=bool)
        self.triggered = False
        self.stale = 0
        self.history = []
        self.cache = {}
        self.decision = None
        self.stopped = False

    def observe(self, epoch, panels):
        if self.stopped or epoch != self.last + 1 or self.pending is not None or len(panels) != self.seed_count:
            raise ValueError("Unresolved or out-of-order monitor event")
        values = []
        for panel in panels:
            _validate(panel, panels[0], 424, self.budget_count)
            values.append(coordinates(panel["core"], weights(panel["models"], 731, 0))[0, :14])
        ids = panels[0]["ids"].tolist()
        if self.last and ids != self.ids:
            raise ValueError("Monitor panel changed")
        self.ids = ids
        self.last = epoch
        values = np.stack(values)
        if epoch % 5 == 0:
            self.reference = values
            self.previous.fill(False)
            self.triggered = False
            self.pending = epoch
        elif self.reference is not None and not self.triggered:
            improvement = values.mean(0) < self.reference.mean(0)
            improvement &= (values < self.reference).sum(0) >= min(2, self.seed_count)
            if np.any(improvement & self.previous):
                self.pending = epoch
                self.triggered = True
            self.previous = improvement
        return self.pending is not None

    def complete(self, candidate):
        if candidate.epoch != self.pending or len(candidate.panels) != self.seed_count:
            raise ValueError("Wrong full Validation event or missing seed")
        old = [] if self.decision is None else self.decision["keep"]
        decision = retain([*self.history, candidate], cache=self.cache, budget_count=self.budget_count)
        self.history.append(candidate)
        self.decision = decision
        self.pending = None
        if (candidate.key in decision["keep"]
                and set(old).issubset(decision["gains"][candidate.key])):
            self.stale = 0
        elif candidate.epoch % 5 == 0:
            self.stale += 1
        self.stopped = self.last >= self.minimum_epochs and self.stale >= 3
        return self.stopped

    def review(self):
        if self.pending is not None or self.decision is None:
            raise ValueError("Complete full Validation before neighbor review")
        done = {c.epoch for c in self.history}
        required = {self.last}
        for candidate in self.history:
            if candidate.key in self.decision["keep"]:
                required.update((candidate.epoch - 1, candidate.epoch + 1))
        return sorted(i for i in required - done if 1 <= i <= self.last)


def sign_off(decision, chosen, hashes, owner, rationale):
    """Bind owner attestation to a retained candidate and all execution dependencies."""
    fields = {"architecture", "config", "kernel", "innovation", "inference", "scorer",
              "postprocessing", "panel", "weight_17", "weight_29", "weight_43"}
    if (chosen not in decision["keep"] or not owner.strip() or not rationale.strip()
            or not fields <= hashes.keys()
            or any(not re.fullmatch("[0-9a-f]{64}", x) for x in hashes.values())):
        raise ValueError("Incomplete freeze record")
    return dict(candidate=chosen, owner=owner, rationale=rationale, sha256=dict(hashes),
                requires_independent_test_authorization=True)
