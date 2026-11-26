"""Same support-conditioned total-position predictor for each real worksite."""

import numpy as np
import torch
from scipy.optimize import minimize

from V8.geometry_addback import direct
from V8.training.model import predict
from V8.training.public_api import adapt


EXPERTS = ("backbone", "link_geometry", "link_geometry_plus_pose", "pose_kernel")
PRIOR = np.array([0.50, 0.125, 0.125, 0.25])


def pose_distances(a, b):
    position = torch.cdist(a['xyz'], b['xyz']).square()
    quaternion = (1 - (a['quat'] @ b['quat'].T).square()).clamp_min(0)
    joint = torch.sin(torch.deg2rad(a['q'][:, None] - b['q'][None]) / 2).square().mean(2)
    return position, quaternion, joint


def pose_scales(s):
    # Infer workspace extent from measured supports, with positive floors for
    # small or poorly excited workspaces. Scales use command data only.
    ds = pose_distances(s, s)
    i, j = torch.triu_indices(len(s['q']), len(s['q']), 1, device=s['q'].device)
    return [d[i, j].median().clamp_min(floor) if len(i) else d.new_tensor(floor)
            for d, floor in zip(ds, (0.01**2, 0.03**2, 0.02**2))]


def pose_kernel(a, b, scales, rating):
    pos, rot, joint = [d / h for d, h in zip(pose_distances(a, b), scales)]
    d = (pos + rot + joint) / 3
    short = torch.exp(-d / (2 * 0.55**2))
    wide = torch.exp(-d / (2 * 1.65**2))
    torch_group = ((a['group'][:, None] == b['group'][None]) & (a['group'][:, None] >= 0))
    ma = a['kg'] * a['kg_mask'] / rating
    mb = b['kg'] * b['kg_mask'] / rating
    return 0.25 + 0.6 * wide + 0.4 * short + 0.3 * wide * torch_group + 4 * wide * ma[:, None] * mb


def kernel_predictions(task):
    s, q = task['support'], task['query']
    y = task['observed'][:, :3]
    scales = pose_scales(s)
    ks = pose_kernel(s, s, scales, task['rating'])
    kq = pose_kernel(q, s, scales, task['rating'])
    precision = task.get('support_extra_variance_mm2', y.new_zeros(len(y)))
    y_mean = y.mean(0)
    relative_variance = precision / (y - y_mean).square().mean().clamp_min(0.01**2)
    noise = 0.035 + relative_variance
    pose = y_mean + kq @ torch.linalg.solve(ks + noise.diag(), y - y_mean)

    coeffs, _, _ = direct.settings(False)
    center = (s['p'] / 1000).mean(0)
    design_s = direct.design(s, center, coeffs)
    design_q = direct.design(q, center, coeffs)
    # Match V8's internal-link expert by suppressing first-connection rotations.
    design_s[:, :, 6:9] = 0
    design_q[:, :, 6:9] = 0
    ds = design_s.flatten(0, 1)
    identity = torch.eye(3, dtype=y.dtype, device=y.device)
    amplitude = 0.01
    normal = ds @ ds.T + amplitude * torch.kron(ks + noise.diag(), identity)
    dual = torch.linalg.solve(normal, y.reshape(-1))
    geo = design_q @ (ds.T @ dual) + amplitude * kq @ dual.reshape(-1, 3)
    return geo, pose


def expert_predictions(net, task):
    backbone = predict(net, task)['total'][:, :3]
    geometry = direct.internal_total(net, task)
    hybrid, pose = kernel_predictions(task)
    return torch.stack((backbone, geometry, hybrid, pose), dim=0)


def support_weights(predictions, truth, groups):
    pose_weights = np.empty(len(truth))
    for ids in groups:
        pose_weights[ids] = 1 / (len(groups) * len(ids))
    residual = (predictions - truth[None]).numpy()
    risks = (np.abs(residual).mean(axis=2) * pose_weights).sum(axis=1)
    scale = max(float(risks.min()), 0.01)
    errors = residual / scale
    # A finite regularization coefficient keeps small supports closer to the
    # common prior. It decreases continuously as distinct pose evidence grows.
    temperature = 0.04 * np.sqrt(16 / len(groups))

    def loss(w):
        mixed = np.einsum('k,kij->ij', w, errors)
        smooth = np.sqrt(mixed**2 + 1e-4)
        entropy = np.log(w / PRIOR)
        objective = np.dot(smooth.mean(axis=1), pose_weights) + temperature * np.dot(w, entropy)
        gradient = np.einsum('kij,ij,i->k', errors, mixed / smooth, pose_weights) / 3
        return objective, gradient + temperature * (entropy + 1)

    result = minimize(loss, PRIOR, jac=True, method='SLSQP', bounds=[(1e-6, 1.0)] * len(PRIOR),
                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1,
                                   'jac': lambda w: np.ones_like(w)},
                      options={'ftol': 1e-10, 'maxiter': 100})
    weights = result.x
    if not result.success or not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        return PRIOR.copy(), risks, 'shared_prior_optimizer_failure'
    return weights, risks, 'support_cross_fit'


@torch.inference_mode()
def predict_packed(net, packed):
    groups = direct.pose_groups(packed['support']['q'])
    all_predictions = expert_predictions(net, packed)
    weights = PRIOR.copy()
    risks = None
    weight_fit = 'shared_prior_insufficient_support_poses'
    if len(groups) >= 2:
        observed = packed['observed'][:, :3]
        held_out = observed.new_empty((len(EXPERTS), *observed.shape))
        for indices, fold in direct.heldout_public(packed, folds=4):
            held_out[:, indices] = expert_predictions(net, fold)
        weights, risks, weight_fit = support_weights(held_out, observed, groups)
    position = torch.einsum('k,kij->ij', all_predictions.new_tensor(weights), all_predictions)
    return {
        'position': position,
        'expert_predictions': all_predictions,
        'weights': dict(zip(EXPERTS, weights.tolist())),
        'support_fold_mae_mm': dict(zip(EXPERTS, risks.tolist())) if risks is not None else None,
        'support_pose_count': len(groups),
        'weight_fit': weight_fit,
    }


def predict_total(net, public):
    """Predict real position only from the standard V8 public JSON input body."""
    answer = predict_packed(net, adapt(public))
    return {
        'frame': 'world',
        'unit': 'mm',
        'total_position_error_mm': answer['position'].tolist(),
        'weights': answer['weights'],
        'support_fold_mae_mm': answer['support_fold_mae_mm'],
        'support_pose_count': answer['support_pose_count'],
        'weight_fit': answer['weight_fit'],
    }
