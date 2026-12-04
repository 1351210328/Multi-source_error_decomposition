"""Frozen V2 orderings. Only public commands, limits and opposite-fold keys enter."""
from copy import copy
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist, pdist


def generator(directory, fold, anchor):
    key = f"{directory}|{fold}|{anchor}".encode()
    return np.random.default_rng(int.from_bytes(sha256(key).digest()[:16], "big"))


def compositions(episode, other, directory, anchor):
    if anchor not in range(5) or episode.fold == other.fold:
        raise ValueError("Expected opposite fold and anchor 0..4")
    candidates, counts = np.unique(other.query[:, 0], return_counts=True)
    if np.any(counts != 6) or np.intersect1d(candidates, episode.configs).size:
        raise ValueError("Incomplete or overlapping opposite query side")
    candidates = generator(directory, episode.fold, anchor).permutation(candidates)
    coordinates = episode.grid.q[candidates] / np.ptp(
        episode.grid.robot["joint_limits_rad"]["value"], axis=1)
    if np.min(cdist(coordinates, episode.coordinates, "chebyshev")) <= .02:
        raise ValueError("V2 violates frozen near-group exclusion")
    distance = cdist(coordinates, coordinates)
    clustered = np.argsort(distance[0], kind="stable")
    closest = np.full(len(candidates), np.inf)
    spread = []
    for _ in candidates:
        selected = np.argmax(closest)
        spread.append(selected)
        np.minimum(closest, distance[selected], out=closest)
        closest[selected] = -np.inf

    result = {}
    for coverage, ordering in (("spread", spread), ("clustered", clustered)):
        q = np.repeat(candidates[ordering], 3)
        for name, triples in (("wide", ((0, 2, 4), (1, 3, 5))), ("narrow", ((2, 4, 5),))):
            loads = []
            for i in range(len(candidates)):
                triple = triples[i % len(triples)]
                offset = i // len(triples) % 3
                loads.extend(triple[offset:] + triple[:offset])
            result[f"{coverage}_{name}"] = np.column_stack((q, loads, np.zeros_like(q)))
    return result


def masked_order(episode, directory):
    """Keep configuration order for fixed panels, shuffle hidden load positions."""
    rng = generator(directory, episode.fold, "hidden")
    result = copy(episode)
    result.query = episode.query.copy()
    for index in range(len(episode.configs)):
        rows = np.where(episode.indices == index)[0]
        result.query[rows] = episode.query[rng.permutation(rows)]
    result.support = episode.support.copy()
    # The support permutation is applied after prefix selection by the caller.
    return result


def support_stats(episode, support):
    q, loads = support[:, :2].T
    unique = np.unique(q)
    span = np.ptp(episode.grid.robot["joint_limits_rad"]["value"], axis=1)
    nearest = cdist(episode.coordinates, episode.grid.q[unique] / span).min(axis=1)
    return np.r_[len(support), len(unique), len(np.unique(loads)), nearest.mean(),
                 np.ptp(episode.grid.loads[loads]), pdist(episode.grid.com[np.unique(loads)]).max(initial=0),
                 np.bincount(loads, minlength=6)]
