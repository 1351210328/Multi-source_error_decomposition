"""Robot-specific conversion of a shared effective G draw to the frozen v5 chart."""
from pathlib import Path
import sys

import numpy as np
from scipy.stats import truncnorm

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS / "geu_v5"))
from geu_v5.installation import perturb

# Scale units match chart_exp [mm,mm,mm,rad,rad,rad], not stage translation [m].
LENGTH = np.array(([True, True, False, False] * 6) + [True]*3 + [False]*3)
LEGACY_UNIT = np.where(LENGTH, .1, .0001)
TRUNCATION = 2.5
TRUNC_STD = float(truncnorm.std(-TRUNCATION, TRUNCATION))
ALPHAS = (1e-4, 3e-4, 9e-4)
BETAS = (3e-5, 1e-4, 3e-4)


def geometry_scales(chain):
    """Lengths of segments from base through ordered joint origins to flange (m)."""
    origins = np.asarray(chain["origins"], dtype=float)
    home = np.asarray(chain["zero_flange"], dtype=float)
    if origins.shape != (6,3) or home.shape != (4,4) or not np.all(np.isfinite(home)):
        raise ValueError("Invalid six-axis chain or home matrix")
    points = np.vstack([np.zeros(3), origins, home[:3,3]])
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = segments.sum()
    if not np.isfinite(total) or total <= 1e-6:
        raise ValueError("No finite characteristic length above FK tolerance")
    # Fixed identically for every asset. Sub-micrometre spacings cannot define a gauge.
    resolved = segments > 1e-6
    local = []
    source = []
    for j in range(7):
        # Base mounting, five intermediate gauges, terminal wrist/flange.
        if j == 0:
            indices = [0] if resolved[0] else [1]
        elif j == 6:
            indices = [6] if resolved[6] else [5]
        else:
            indices = [j, j+1]
        chosen = [n for n in indices if resolved[n]]
        if chosen:
            local.append(float(np.mean(segments[chosen])))
            source.append("mean(" + ",".join("d"+str(n) for n in chosen) + ")")
        else:
            # Use the closest resolvable segment towards the same wrist/base first.
            neighbor = [n for n in range(7) if abs(n-j) <= 2 and resolved[n]]
            if neighbor:
                nearest = min(neighbor, key=lambda n:(abs(j-n), n))
                local.append(float(segments[nearest]))
                source.append(f"d{nearest}: adjacent coincidence, nearest local segment")
            else:
                local.append(float(total))
                source.append("sum(d): no resolved segment within two indices")
    return dict(global_m=float(total), segments_m=segments, local_m=np.array(local),
                source=source)


def sample_z(seed):
    """Common comparison seeds intentionally give identical z across geometries."""
    rng = np.random.default_rng(seed)
    return truncnorm.rvs(-TRUNCATION, TRUNCATION, size=30, random_state=rng) / TRUNC_STD


def physical_scales(chain, alpha=3e-4, beta=1e-4, global_length=False):
    if not (ALPHAS[0] <= alpha <= ALPHAS[-1] and BETAS[0] <= beta <= BETAS[-1]):
        raise ValueError("G scales outside the proposed bounded scenarios")
    axes = np.asarray(chain["axes"])
    if axes.shape != (6,3) or not np.all((axes==0)|(axes==1)) or not np.all(axes.sum(axis=1)==1):
        raise ValueError("Local joint axes must match composed USD Cartesian drive-axis codes")
    measure = geometry_scales(chain)
    gauges = measure["local_m"] if not global_length else np.repeat(measure["global_m"],7)
    scale = np.full(30, float(beta))
    scale[LENGTH] = alpha * 1000 * np.repeat(gauges,[2]*6+[3])
    return scale


def perturb_scaled(chain, z, alpha=3e-4, beta=1e-4, global_length=False):
    z = np.asarray(z,dtype=float)
    if z.shape != (30,) or not np.isfinite(z).all() or np.any(np.abs(z) > TRUNCATION/TRUNC_STD+1e-14):
        raise ValueError("Invalid standardized G draw")
    # Exact same insertion frames and Exp as v5. undo its fixed internal fixture scales.
    return perturb(chain, z * physical_scales(chain, alpha, beta, global_length) / LEGACY_UNIT)

