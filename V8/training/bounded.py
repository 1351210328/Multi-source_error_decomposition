"""Bounded unknown-field MAP update with Jacobian of the inverse tanh transformation."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def update(
    state,
    prior,
    sd,
    mask,
    jac,
    noise_free,
    orientation,
    gram,
    reach,
    angle_noise,
    amplitude,
    amplitude_sd,
):
    old = np.asarray(state)
    free = ~np.asarray(mask, dtype=bool)
    if not free.any():
        return old
    J = jac[:, :3, free]
    Q = np.diag(1 / np.square(sd[free]))
    linear = (old - prior)[free] / np.square(sd[free])
    if orientation is not None:
        observed, sel = orientation
        A = jac[sel, 3:, :][:, :, free].reshape(-1, free.sum())
        Q += A.T @ A / angle_noise**2
        linear -= A.T @ observed.ravel() / angle_noise**2
    # gram is the dimensionless covariance of the unconstrained residual field.
    L = cho_factor(gram + 0.015 * np.eye(len(gram)), lower=True, check_finite=False)
    A0 = np.maximum(np.asarray(amplitude), 0.03)
    target = noise_free
    N = len(target)

    def value(x):
        d = x[:-3]
        gap = np.exp(x[-3:])
        y = target - np.einsum("ncf,f->nc", J, d)
        index = np.argmax(np.abs(y), 0)
        axis = np.arange(3)
        h = y[index, axis]
        amp = np.abs(h) + gap + 0.012
        v = y / amp
        one = 1 - v * v
        z = np.arctanh(v)
        inv = cho_solve(L, z, check_finite=False)
        p = np.log(amp / A0) / amplitude_sd
        f = (
            0.5 * (z * inv).sum()
            + np.log(amp * one).sum()
            + 0.5 * p @ p
            + 0.5 * d @ Q @ d
            + linear @ d
        )
        gv = (inv - 2 * v) / one
        ga = (N - (gv * v).sum(0) + p / amplitude_sd) / amp
        gy = gv / amp
        gy[index, axis] += np.sign(h) * ga
        grad = np.r_[Q @ d + linear - np.einsum("ncf,nc->f", J, gy), ga * gap]
        return f, grad

    norm = 1 / np.sqrt(
        np.diag(Q) + np.square(J).sum((0, 1)) / max(float(np.mean(A0 * A0)), 0.02)
    )
    norm = np.r_[np.maximum(norm, 1e-8), np.ones(3)]
    x0 = np.r_[
        np.zeros(free.sum()), np.log(np.maximum(0.1 * A0, A0 - np.max(abs(target), 0)))
    ]
    lb = np.full(old.shape, -np.inf)
    lb[9:] = 0.0
    lb = np.r_[(lb[free] - old[free]) / norm[:-3], [-9.0] * 3]
    upper = np.full(old.shape, np.inf)
    upper[15:] = 1.0
    ub = np.r_[(upper[free] - old[free]) / norm[:-3], [6.0] * 3]

    def fn(v):
        f, g = value(v * norm)
        return f, g * norm

    result = minimize(
        fn,
        x0 / norm,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lb, ub)),
        options={"maxiter": 70, "ftol": 2e-8},
    )
    if not np.isfinite(result.fun) or result.fun >= value(x0)[0]:
        return old
    out = old.copy()
    out[free] += result.x[:-3] * norm[:-3]
    return out
