"""Score one support/query task. All distances are in physical output units."""
import numpy as np
from scipy.spatial.transform import Rotation

SOURCES = ("installation", "joint", "payload", "unknown")


def array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(float)
    return np.asarray(value, dtype=float)


def vector_rmse(data):
    return float(np.sqrt(np.mean(np.sum(data**2, axis=-1))))


def rotation_distance(predicted, target):
    rp = Rotation.from_rotvec(predicted, degrees=True)
    rt = Rotation.from_rotvec(target, degrees=True)
    return np.rad2deg((rp * rt.inv()).magnitude())


def masked_completion(task, pred, strict):
    targets = task["targets"]["completion"]
    completed = pred["completion"]
    field_sets = [(targets["scene"], completed["scene"])]
    field_sets.extend((fields, completed["load_groups"][g])
                      for g, fields in targets["load_groups"].items())
    values = {}
    for expected, returned in field_sets:
        for key, label in expected.items():
            entry = returned[key]
            truth = array(label["value"]).reshape(-1)
            obs = np.broadcast_to(np.asarray(entry["observed_mask"], bool), truth.shape)
            provided = entry["completed_value"]
            if isinstance(provided, (tuple, list)):
                estimate = np.array([np.nan if v is None else float(v) for v in provided])
            elif provided is None:
                estimate = np.full(truth.shape, np.nan)
            else:
                estimate = array(provided).reshape(-1)
            status = np.broadcast_to(np.asarray(entry["status"]), truth.shape)
            hidden = np.broadcast_to(np.asarray(label["loss_mask"], bool), truth.shape)
            if not np.array_equal(obs, status == "observed"):
                raise ValueError(f"{key}: inconsistent recorded status")
            if np.any(obs & ~np.isclose(estimate, truth, atol=2e-6, rtol=3e-6)):
                raise ValueError(f"{key}: changed a supplied field")
            invalid_unresolved = int(np.count_nonzero((status == "unresolved") & np.isfinite(estimate)))
            if strict and invalid_unresolved:
                raise ValueError(f"{key}: unresolved field emitted a numeric value")
            if np.any((status != "unresolved") & ~np.isfinite(estimate)):
                raise ValueError(f"{key}: non-finite completed value")
            estimated = hidden & (status == "imputed")
            stats = values.setdefault(key, {"count": 0, "estimated": 0, "abs_error_sum": 0.0,
                                            "squared_error_sum": 0.0, "numeric_unresolved": 0})
            stats["numeric_unresolved"] += invalid_unresolved
            if key == "installation_rotation_wxyz":
                if hidden.any():
                    stats["count"] += 1
                    if estimated.all():
                        p = Rotation.from_quat(estimate, scalar_first=True)
                        t = Rotation.from_quat(truth, scalar_first=True)
                        angle = float(np.rad2deg((p*t.inv()).magnitude()))
                        stats["estimated"] += 1
                        stats["abs_error_sum"] += angle
                        stats["squared_error_sum"] += angle**2
                continue
            err = estimate[estimated] - truth[estimated]
            stats["count"] += int(hidden.sum())
            stats["estimated"] += int(estimated.sum())
            stats["abs_error_sum"] += float(np.abs(err).sum())
            stats["squared_error_sum"] += float(np.square(err).sum())
    return values


def score_total(task, pred):
    total = array(pred["total"])
    rows = task["targets"]["query"]
    if total.shape != (len(rows), 6) or not np.isfinite(total).all():
        raise ValueError("Wrong total prediction shape or non-finite output")
    pos = np.array([r["total_position_mean_mm"] for r in rows])
    single = np.array([r["total_position_observed_mm"] for r in rows])
    rot = np.array([r["total_orientation_rotvec_deg"] for r in rows])
    err = total[:,:3] - pos
    angle = rotation_distance(total[:,3:], rot)
    return {"query_count":len(rows), "position_vector_rmse_mm":vector_rmse(err),
            "position_axis_rmse_mm":np.sqrt(np.square(err).mean(0)).tolist(),
            "position_axis_mae_mm":np.abs(err).mean(0).tolist(),
            "position_norm_p95_mm":float(np.quantile(np.linalg.norm(err,axis=-1),.95)),
            "position_single_vector_rmse_mm":vector_rmse(total[:,:3]-single),
            "orientation_geodesic_rmse_deg":float(np.sqrt(np.square(angle).mean())),
            "orientation_geodesic_mae_deg":float(angle.mean()),
            "truth_total_position_rms_mm":vector_rmse(pos), "truth_total_angle_rms_deg":vector_rmse(rot)}


def score(task, pred, include_completion=True, strict=True):
    rows = task["targets"]["query"]
    total = array(pred["total"])
    parts = array(pred["parts"])
    if total.shape != (len(rows), 6) or parts.shape != (len(rows), 4, 6):
        raise ValueError("Wrong total or contribution shape")
    if not np.isfinite(parts).all() or not np.isfinite(total).all():
        raise ValueError("Non-finite query output")
    pos = np.array([r["total_position_mean_mm"] for r in rows])
    single = np.array([r["total_position_observed_mm"] for r in rows])
    rot = np.array([r["total_orientation_rotvec_deg"] for r in rows])
    truth = np.array([[r["contributions"][s]["position_mean_mm"] +
                       r["contributions"][s]["orientation_rotvec_deg"]
                       for s in SOURCES] for r in rows])
    if not np.allclose(truth.sum(1), np.column_stack([pos,rot]), atol=3e-5):
        raise ValueError("Inconsistent truth reference")
    closure = np.max(np.abs(total - parts.sum(1)), axis=0)
    if np.max(closure) > 5e-5:
        raise ValueError("Component closure failed")
    src = parts - truth
    metrics = score_total(task, pred)
    metrics["max_component_closure"] = closure.tolist()
    metrics["cancelling_position_error_mm"] = float((np.linalg.norm(src[:,:,:3],axis=-1).sum(1)
                                          - np.linalg.norm(src[:,:,:3].sum(1),axis=-1)).mean())
    metrics["sources"] = {}
    for i,s in enumerate(SOURCES):
        metrics["sources"][s] = {"error_position_rmse_mm":vector_rmse(src[:,i,:3]),
                                 "truth_position_rms_mm":vector_rmse(truth[:,i,:3]),
                                 "error_rotvec_rmse_deg":vector_rmse(src[:,i,3:]),
                                 "truth_rotvec_rms_deg":vector_rmse(truth[:,i,3:])}
    if include_completion:
        metrics["completion"] = masked_completion(task, pred, strict)
    return metrics
