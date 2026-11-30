"""Active v5.2 observation and model input contracts."""
import numpy as np

from geu_v5.physics import chart_exp, chart_log
from geu_v5.tasks import public_payload as _payload, PUBLIC_CATEGORIES as _V51_CATEGORIES


CATEGORIES = {
    **{key: value for key, value in _V51_CATEGORIES.items()
       if key not in {"robot_noise", "sensor_noise"}},
    "repeat_field": ("repeat_kernel", "repeat_lengths", "repeat_covariance"),
}


def public_payload(rows, visible, *, support):
    """Filter using the exact v5.2 whitelist. Sweep is a relationship, not a seed."""
    # In a deployment without an observed sweep correspondence, omit it.
    if not rows or all("episode_sweep" not in row for row in rows):
        return _payload(rows, visible, support=support, categories=CATEGORIES)
    if any(type(row.get("episode_sweep")) is not int or row["episode_sweep"] not in (0,1,2) for row in rows):
        raise ValueError("Sweep metadata must be complete and episode-local")
    return _payload(rows,visible,support=support,categories=CATEGORIES,row_features=("episode_sweep",))


def compose(t00, g, e, r):
    """Add left-chart coordinates once, then reconstruct the pose in SE(3)."""
    g, e, r, t00 = map(np.asarray, (g,e,r,t00))
    if (g.ndim != 3 or g.shape[-1] != 6 or e.shape != g.shape
            or t00.shape != (*g.shape[:-1],4,4)
            or r.ndim != 3 or r.shape[0] != g.shape[0] or r.shape[-1] != 6):
        raise ValueError("Expected G/E[q,load,6], R[q,sweep,6], and T00[q,load,4,4]")
    if not all(np.isfinite(x).all() for x in (g,e,r,t00)):
        raise ValueError("Invalid observation values")
    total = (g+e)[:,:,None,:]+r[:,None,:,:]
    if np.any(np.linalg.norm(total[...,3:],axis=-1) >= np.pi):
        raise ValueError("Pose outside the principal logarithm chart")
    pose = chart_exp(total) @ t00[:,:,None,:,:]
    return total, pose


def recover(t00, pose):
    return chart_log(pose @ np.linalg.inv(t00[:,:,None,:,:]))


def labels(t00, g, e, r):
    total, pose = compose(t00,g,e,r)
    # Store condition G/E and q/sweep R once; expand each by relational join.
    return {"G":g,"E":e,"R":r,"total":total}, pose

