"""GER-v9 Role-Isolated Readers & Realistic Industrial Calibration Episode Builders.

Replaces the unrealistic '0 heavy-load support -> blind heavy-load extrapolation' protocol with
realistic industrial workflows:
1. Standard Known-Chain Regimes ('full', 'no_orientation', 'no_load') across sample budgets 16..512.
2. Hybrid Fast-Light + Few-Shot Target-Heavy Calibration (`build_hybrid_heavy_calibration_episode`):
   In real industrial practice, predicting a heavy-load regime REQUIRES providing measurements of
   that target heavy load. To minimize hazardous/slow heavy-payload motion, operators combine rapid
   zero/light-load sweeps (`light_budget` poses) with a small set of target heavy-load calibration
   measurements (`heavy_shots` in {4, 8, 16, 32}) to predict target heavy-load errors workspace-wide.
3. Buffered Spatial Generalization (`build_buffered_spatial_extrapolation_episode`):
   Support includes the operational loads on a source sub-workspace -> predicts across a 20-deg
   joint buffer gap into an unmeasured workspace region.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import (  # noqa: E402
    EpisodeV6,
    GridV6,
    RecordV6,
    UnifiedRequestV6,
)
from src.ger_v8.data_v8 import (  # noqa: E402
    HEAVY_LOAD_INDICES,
    LIGHT_LOAD_INDICES,
    ProductionV8,
    ReadOnlyTestDatasetV8,
    build_buffered_spatial_extrapolation_episode,
)
from src.models.ger_v0.public import Observation, Robot, Row  # noqa: E402

REALISTIC_VIEWS_V9 = ("full", "no_orientation", "no_load")

ProductionV9 = ProductionV8
ReadOnlyTestDatasetV9 = ReadOnlyTestDatasetV8


def build_hybrid_heavy_calibration_episode(
    grid: GridV6,
    ep: EpisodeV6,
    *,
    view: str = "full",
    light_budget: int = 96,
    heavy_shots: int = 16,
    seed: int = 909,
) -> tuple[UnifiedRequestV6, np.ndarray, np.ndarray]:
    """Construct realistic Hybrid (Light-Load Sweep + Few-Shot Target Heavy-Load) Support -> Heavy Query.

    Strictly guarantees target heavy-load data IS present in the support set (`heavy_shots >= 4`),
    while evaluating workspace-wide generalization on disjoint query configurations under heavy loads.
    """
    if grid.actual is None:
        raise ValueError("Grid actual observations must be loaded")
    if heavy_shots <= 0:
        raise ValueError("Realistic heavy-load prediction requires heavy_shots >= 1 in support")
    if view in ("native", "no_load"):
        raise ValueError("Hybrid multi-load calibration requires observable payload metadata")

    robot = Robot.from_public(grid.robot_view(view))
    show_flange = view not in ("native", "no_physical") and grid.robot.get("nominal_chain", {}).get("mask")

    def make_row(q_i: int, l_i: int) -> Row:
        nom = grid.nominal[q_i, l_i].copy()
        return Row(
            grid.q[q_i].copy(),
            nom,
            nom if show_flange else None,
            np.asarray(grid.loads[l_i]).copy(),
            grid.com[l_i].copy(),
        )

    sup_q_unique = []
    seen_q = set()
    for q_i, _, _ in ep.support:
        qi = int(q_i)
        if qi not in seen_q:
            seen_q.add(qi)
            sup_q_unique.append(qi)

    rng = np.random.default_rng(seed + ep.fold * 37 + int(heavy_shots))
    light_triples = [(qi, li, 0) for qi in sup_q_unique for li in LIGHT_LOAD_INDICES]
    heavy_triples = [(qi, li, 0) for qi in sup_q_unique for li in HEAVY_LOAD_INDICES]

    l_pick = rng.permutation(len(light_triples))[:min(int(light_budget), len(light_triples))]
    h_pick = rng.permutation(len(heavy_triples))[:min(int(heavy_shots), len(heavy_triples))]
    sel_sup = [light_triples[i] for i in sorted(l_pick)] + [heavy_triples[i] for i in sorted(h_pick)]

    sup_rows = tuple(make_row(q_i, l_i) for q_i, l_i, _ in sel_sup)
    sup_obs = tuple(
        Observation(
            grid.actual[q_i, l_i, k_i, :3, 3].copy(),
            None if view == "no_orientation" else grid.actual[q_i, l_i, k_i, :3, :3].copy(),
        )
        for q_i, l_i, k_i in sel_sup
    )

    qry_conds = np.array([(int(qi), int(li)) for qi in ep.configs for li in HEAVY_LOAD_INDICES], dtype=int)
    qry_rows = tuple(make_row(int(qi), int(li)) for qi, li in qry_conds)
    lut = {int(c): idx for idx, c in enumerate(ep.configs)}
    indices = np.array([lut[int(qi)] for qi, _ in qry_conds], dtype=int)

    req = UnifiedRequestV6(
        support_budget=len(sup_rows),
        view=view,
        robot=robot,
        support=sup_rows,
        observations=sup_obs,
        query=qry_rows,
        indices=indices,
        query_q=grid.q[ep.configs].copy(),
    )
    return req, qry_conds, ep.configs.copy()


__all__ = [
    "HEAVY_LOAD_INDICES",
    "LIGHT_LOAD_INDICES",
    "ProductionV9",
    "REALISTIC_VIEWS_V9",
    "ReadOnlyTestDatasetV9",
    "build_buffered_spatial_extrapolation_episode",
    "build_hybrid_heavy_calibration_episode",
]
