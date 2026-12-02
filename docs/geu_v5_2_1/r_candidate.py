"""Shared, proposed virtual GER field laws. No hardware calibration or production path."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geu_v5_2"))
from random_field import Field


R_DESIGN = {
    "kernel": "matern32", "normalized_ard_mid": [.20, .24, .28, .32, .36, .40],
    "length_factors": {"low": .5, "mid": 1., "high": 1.5},
    "translation_std_mm": {"low": .015, "mid": .05, "high": .15},
    "rotation_std_rad": {"low": .00003, "mid": .00010, "high": .00030},
    "off_diagonal_correlations": {"independent": 0., "common": .2},
    "ensemble_mean": [0.]*6, "independent_sweeps": True,
    "scope": "one shared global scenario, every representative",
}


def candidate_field(amplitude="mid", length="mid", correlation="independent"):
    """Return the immutable original v5.2 sampler specification for one scenario."""
    try:
        scales = (np.asarray(R_DESIGN["normalized_ard_mid"])*R_DESIGN["length_factors"][length])
        sigmas = np.array([R_DESIGN["translation_std_mm"][amplitude]]*3 +
                          [R_DESIGN["rotation_std_rad"][amplitude]]*3)
        rho = R_DESIGN["off_diagonal_correlations"][correlation]
    except KeyError as error:
        raise ValueError(f"Unknown candidate field scenario {error}") from error
    corr = np.full((6, 6), rho, dtype=float)
    np.fill_diagonal(corr, 1.)
    covariance = corr * np.outer(sigmas, sigmas)
    return Field(R_DESIGN["kernel"], tuple(scales), tuple(map(tuple, covariance)))
