"""Train tasks use audited fold keys and expose only first-repeat support poses."""
from dataclasses import replace

import numpy as np
from scipy.spatial.distance import cdist

from src.models.ger_v0.data import Episode


class SupportPoses:
    """An indexed support view, never an array of query measurements."""

    def __init__(self, poses, candidates):
        self._allowed = np.zeros(poses.shape[:2], dtype=bool)
        self._allowed[tuple(candidates.T)] = True
        self._first = np.full((*self._allowed.shape, 4, 4), np.nan)
        self._first[self._allowed] = poses[self._allowed, 0]

    def __getitem__(self, key):
        q, load, repeat, *tail = key
        if (np.any(np.asarray(repeat) != 0) or np.any(np.asarray(q) < 0)
                or np.any(np.asarray(load) < 0) or not self._allowed[q, load].all()):
            raise ValueError("Only first-repeat support poses are available")
        return self._first[(q, load, *tail)]


def train_episodes(data, record):
    if record.role != "Train":
        raise ValueError("Only Train records can supply fitting episodes")
    grid = data.grid(record)
    with np.load(data._path(record, "episodes.npz"), allow_pickle=False) as source:
        tables = {key: source[key] for key in source.files
                  if key == "budgets" or key.endswith(("_R1_support", "_R1_query", "_R2_query"))}
    episodes = tuple(Episode(grid, tables, fold) for fold in (0, 1))
    left, right = episodes
    if (len(left.query) + len(right.query) != len(grid.q) * len(grid.loads)
            or np.any(cdist(left.coordinates, right.coordinates, "chebyshev") <= .02)):
        raise ValueError("Train query folds must partition the grid with disjoint groups")
    # The archived NPZ member is compressed as a whole. Slice immediately into
    # separate fold-local support buffers, including candidates for V2.
    with np.load(data._path(record, "observations.npz"), allow_pickle=False) as source:
        poses = source["pose_m"]
        for episode, other in ((left, right), (right, left)):
            episode.grid = replace(grid, actual=SupportPoses(poses, other.query))
    return episodes


def query_targets(data, record, episode):
    if record.role != "Train":
        raise ValueError("Supervision requires a Train record")
    ge, r = data.train_labels(record)
    return ge[tuple(episode.query.T)], r[episode.configs]
