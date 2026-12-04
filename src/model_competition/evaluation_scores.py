"""Scorer-side Gaussian panel, physical contrasts and hidden references."""
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_solve, cholesky, pinvh
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtri

from docs.geu_v5.geu_v5.physics import chart_exp, log_rot, chain_frames, gravity_torques
from src.models.ger_v0.data import ROOT, json_read
from src.models.ger_v0.probability import matern32
from src.models.ger_v0.validation import panel

LEVELS = np.array([.5, .8, .95])
Z = ndtri((1 + LEVELS) / 2)


@lru_cache(maxsize=1)
def protocol():
    return json_read(ROOT / "configs/generation_parameter_protocol.repeat_shared.production.json")


class Oracle:
    """Additional-information reference. Isolated from every condition() call."""

    def __init__(self, episode, keys, model, truth):
        config = protocol()
        ref = config["parameters"]["r_covariance_by_model"][model]
        self.var = np.repeat([ref["sigma_translation_mm"], ref["sigma_rotation_rad"]], 3) ** 2
        self.rho = config["R"]["repeat_shared_fraction"]
        q = np.unique(keys[:, 0])
        span = np.ptp(episode.grid.robot["joint_limits_rad"]["value"], axis=1)
        length = config["R"]["length"]
        s = episode.grid.q[q] / span / length
        self.p = episode.coordinates / length
        gram = matern32(cdist(s, s), 1.)
        self.cross = matern32(cdist(s, self.p), 1.)
        try:
            factor = cholesky(gram, lower=True)
            if factor.diagonal().min() < 1e-6:
                raise np.linalg.LinAlgError
            self.weights = cho_solve((factor, True), self.cross)
        except np.linalg.LinAlgError:
            self.weights = pinvh(gram, rtol=1e-12) @ self.cross
        self.mean = self.weights.T @ truth["R"][q, 0]

    def covariance(self, left, right, c):
        prior = matern32(np.linalg.norm(self.p[left] - self.p[right], axis=1), 1.)
        reduction = np.einsum("ij,ij->j", self.cross[:, left], self.weights[:, right])
        return (prior - c*c*reduction)[:, None] * self.var


class Panel:
    def __init__(self, episode, cuts, seed):
        blocks, pairs = panel(episode.coordinates, cuts, seed)
        self.blocks = np.array(blocks)
        self.pairs = pairs
        self.indices = np.concatenate(pairs)
        self.count = np.array(list(map(len, pairs)))
        self.bins = np.repeat(np.arange(3), self.count)
        self.i, self.j = np.triu_indices(self.blocks.shape[1], 1)
        x = episode.coordinates[self.blocks]
        self.levels = np.searchsorted(cuts, np.linalg.norm(x[:, self.i] - x[:, self.j], axis=-1),
                                      side="right")
        rng = np.random.default_rng(seed)
        self.point_noise = rng.standard_normal((6, 128))
        self.draws = rng.standard_normal((len(blocks), 64, self.blocks.shape[1]*6))

    def joint(self, field, residual, scale):
        size = self.blocks.shape[1] * 6
        units = np.tile(scale, size // 6)
        covariance = np.stack([field.covariance(block) for block in self.blocks])
        factor = np.linalg.cholesky(covariance / np.outer(units, units))
        target = residual[self.blocks].reshape(-1, size)
        white = np.linalg.solve(factor, target[..., None])
        logdet = np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(1)
        nll = .5 * ((np.sum(white**2, axis=(1, 2)) + 2*logdet) / size + np.log(2*np.pi))
        draws = self.draws @ factor.transpose(0, 2, 1)
        energy = np.linalg.norm(draws - target[:, None], axis=2).mean() - .5 * np.mean(
            [pdist(sample).mean() for sample in draws])
        samples = draws.reshape(len(draws), 64, -1, 6)
        delta = np.sqrt(np.abs(samples[:, :, self.i] - samples[:, :, self.j])).mean(1)
        truth = residual[self.blocks]
        score = (np.sqrt(np.abs(truth[:, self.i] - truth[:, self.j])) - delta)**2
        present = np.unique(self.levels)
        values = np.zeros((3, 6))
        for level in present:
            values[level] = score[self.levels == level].mean(0)
        return {"joint": np.array([nll.mean(), energy, values[present].mean()]),
                "vs_bins": values, "vs_available": np.isin(np.arange(3), present).astype(float)}

    def probability(self, field, actual, scale, oracle, repeat, other=None):
        observed = actual - field.mean
        residual = observed / scale
        marginal = field.marginal
        units = np.outer(scale, scale)
        std_cov = marginal / units
        factor = np.linalg.cholesky(std_cov)
        white = np.linalg.solve(factor, residual[..., None])
        logdet = np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(1)
        nll = .5 * ((np.sum(white**2, axis=(1, 2)) + 2*logdet) / 6 + np.log(2*np.pi))
        sd = np.sqrt(np.diagonal(marginal, axis1=1, axis2=2))
        z = np.abs(observed) / sd
        widths = 2 * Z[:, None, None] * sd
        radius = np.max(np.abs(factor @ self.point_noise) / (sd/scale)[..., None], axis=1)
        simultaneous = np.quantile(radius, LEVELS, axis=1)
        c = oracle.rho if repeat else 1.
        idx = np.arange(len(actual))
        reference = oracle.covariance(idx, idx, c)
        pairs = field.covariance_pairs(self.indices)
        left, right = self.indices.T
        cross_ref = oracle.covariance(left, right, c)
        second = np.zeros((4, 6, 6))
        second[0] = residual.T @ residual / len(residual) - std_cov.mean(0)
        moments = np.zeros((3, 6, 6))
        distance = np.zeros(4)
        distance[0] = np.linalg.norm((marginal - reference[:, None]*np.eye(6))/units, axis=(1, 2)).mean()
        for b in np.flatnonzero(self.count):
            mask = self.bins == b
            i, j = left[mask], right[mask]
            cross = pairs[mask]
            second[b+1] = (residual[i].T @ residual[j] / len(i) - cross.mean(0)/units)
            distance[b+1] = np.linalg.norm(
                (cross - cross_ref[mask, :, None]*np.eye(6))/units, axis=(1, 2)).mean()
            diagonal = np.diagonal(cross, axis1=1, axis2=2)
            moments[b, :4] = np.stack([(actual[i]-actual[j])**2,
                                   (field.mean[i]-field.mean[j])**2 + sd[i]**2 + sd[j]**2 - 2*diagonal,
                                   actual[i]*actual[j], field.mean[i]*field.mean[j]+diagonal]).mean(axis=1)
            if repeat == 0 and other is not None:
                # R2 = eta R1 + independent innovation. Conditioning uses R1 alone.
                moments[b, 4] = (actual[i]*other[j]).mean(0)
                moments[b, 5] = field.kernel.eta * moments[b, 3]
        return {
            **self.joint(field, residual, scale),
            "marginal_nll": np.asarray(nll.mean()), "cov": second,
            "available": np.r_[1., self.count > 0], "pairs": self.count.astype(float),
            "spatial": moments[:, :4], "oracle_cov": distance,
            "oracle_var_mae": np.mean(np.abs(sd**2-reference), axis=0),
            "oracle_mean_mse": np.mean((field.mean-c*oracle.mean)**2, axis=0),
            "coverage": np.mean(z <= Z[:, None, None], axis=1), "width": widths.mean(1),
            "joint_coverage": np.mean(z.max(axis=1) <= simultaneous, axis=1),
            "joint_width": (2*simultaneous[..., None]*sd).mean(1),
        }, sd, moments[:, 4:]


def physical_bins(g, e, r):
    """Last dimensions are translation/rotation and G,E,R,h_GE,h_GER."""
    def magnitude(x):
        return np.linalg.norm(x.reshape(*x.shape[:-1], 2, 3), axis=-1)

    def cancellation(x, denominator):
        return 1 - np.divide(magnitude(x), denominator, out=np.full_like(denominator, np.nan),
                             where=denominator > 0)
    a, b, c = map(magnitude, (g, e, r))
    return np.stack([a, b, c, cancellation(g+e, a+b), cancellation(g+e+r, a+b+c)], axis=-1)


def mechanics(grid):
    robot = grid.robot
    chain = robot["nominal_chain"]["value"]
    pre, axes, post, flange = [np.asarray(chain[k]) for k in (
        "joint_pre_m", "joint_axis_local", "joint_post_m", "link6_to_flange_m")]
    home, _, points = chain_frames(np.zeros(6), pre, axes, post)
    segments = np.linalg.norm(np.diff(np.vstack([np.zeros(3), points, (home[-1]@flange)[:3, 3]]),
                                      axis=0), axis=1)
    body, directions, origins = chain_frames(grid.q, pre, axes, post)
    torque = gravity_torques(body[:, None], directions[:, None], origins[:, None],
                             np.asarray(robot["link_mass_kg"]["value"]),
                             np.asarray(robot["link_com_body_m"]["value"]), grid.nominal,
                             grid.loads, grid.com, [0., 0., -9.81])
    return segments, np.linalg.norm(torque, axis=-1)


def train_bins(dataset):
    records = dataset.records("Train")
    if len(records) != 7419 or any(r.role != "Train" for r in records):
        raise ValueError("V4 thresholds require full Train")
    # One entry per q, load, repeat. Common G/E repeated uniformly across sweeps.
    values = np.empty((len(records), 400, 6, 3, 2, 5), dtype=np.float64)
    torques = np.empty((len(records), 400, 6))
    segments = {}
    for i, record in enumerate(records):
        lengths, torques[i] = mechanics(dataset.grid(record))
        segments[record.model] = lengths.tolist()
        ge, r = dataset.train_labels(record)
        g, e = np.split(ge[:, :, None, :], 2, axis=-1)
        values[i] = physical_bins(*np.broadcast_arrays(g, e, r[:, None]))
    cuts = np.empty((2, 5, 2))
    for group, metric in np.ndindex(2, 5):
        v = values[..., group, metric].flatten()
        cuts[group, metric] = np.nanquantile(v, [1/3, 2/3], overwrite_input=True)
    length = np.sum(list(segments.values()), axis=1)
    return dict(source=cuts.tolist(), segments_m=segments,
                length_m=np.quantile(length, [1/3, 2/3]).tolist(),
                torque_nm=np.quantile(torques, [1/3, 2/3]).tolist())


def physical(episode, truth, prediction, repeat, thresholds):
    q, load = episode.query.T
    g, e = truth["G"][q, load], truth["E"][q, load]
    r = truth["R"][q, repeat]
    gh, eh = prediction.g_hat, prediction.e_hat
    rh = prediction.field.mean[episode.indices]
    order = np.lexsort((load, q))
    if not np.array_equal(load[order].reshape(-1, 6), np.tile(np.arange(6), (len(q)//6, 1))):
        raise ValueError("V4 needs all six load cases")

    def differences(a, b):
        a, b = (x[order].reshape(-1, 6, 6) for x in (a, b))
        left, right = [0, 1, 2, 2, 2], [1, 2, 3, 4, 5]
        return np.stack([np.diff(x, axis=0).reshape(-1, 6) for x in (a, b)]), (
            np.stack([x[:, right]-x[:, left] for x in (a, b)]))

    dg, gload = differences(g, gh)
    _, de = differences(e, eh)

    def direction(a, b):
        a, b = (x.reshape(*x.shape[:-1], 2, 3) for x in (a, b))
        norm = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
        valid = norm > 1e-20
        cosine = np.divide((a*b).sum(-1), norm, out=np.zeros_like(norm), where=valid)
        return np.stack([cosine.mean(0), valid.mean(0)])

    values = physical_bins(g, e, r)
    bins = (values[..., None] >= thresholds).sum(-1)
    bins[~np.isfinite(values)] = 3
    # One q per load in each stratum. Numerators and denominators stay separate.
    result = np.empty((2, 5, 4, 6, 9))
    for group in range(2):
        sl = slice(3*group, 3*group+3)
        err = [gh-g, eh-e, rh-r, prediction.y_hat-truth["total"][q, load, repeat]]
        matrix = np.column_stack([np.ones(len(q)), *(np.sum(x[:, sl]**2, axis=1) for x in err),
                                  *(np.linalg.norm(x[:, sl], axis=1) for x in (g, e, r, g+e+r))])
        key = (bins[:, group] * 6 + load[:, None] + 24*np.arange(5)).ravel()
        packed = np.bincount((key[:, None]*9+np.arange(9)).ravel(),
                             np.repeat(matrix, 5, axis=0).ravel(), minlength=5*4*6*9)
        result[group] = packed.reshape(5, 4, 6, 9) / (len(q)/6)
    extra = {}
    if hasattr(episode, "torque_bins"):
        torque = episode.torque_bins[q[order], load[order]].reshape(-1, 6)[:, [1, 2, 3, 4, 5]]
        indicator = np.eye(3)[torque]
        extra["torque_fraction"] = indicator.mean(0)
        extra["torque_error"] = np.einsum("qlb,qla->lba", indicator, (de[0]-de[1])**2)/len(torque)
    return {**extra, "delta_g_mse": ((dg[0]-dg[1])**2).mean(0), "delta_g_direction": direction(*dg),
            "g_power": np.stack([g**2, gh**2]).mean(1), "load_g_power": (gload**2).mean(1),
            "delta_e_mse": ((de[0]-de[1])**2).mean(0), "delta_e_direction": direction(*de),
            "delta_e_power": (de**2).mean(1), "strata": result}


def point(episode, prediction, truth, repeat, total_only=False):
    q, load = episode.query.T
    y = truth["total"][q, load, repeat]
    fitted = chart_exp(prediction.y_hat) @ episode.grid.nominal[q, load]
    actual = episode.grid.actual[q, load, repeat]
    xyz = 1000*np.linalg.norm(actual[:, :3, 3] - fitted[:, :3, 3], axis=1)
    angle = np.linalg.norm(log_rot(fitted[:, :3, :3].transpose(0, 2, 1) @ actual[:, :3, :3]), axis=1)
    pose = np.column_stack([xyz, angle])
    results = {"pose_mse": (pose**2).mean(0), "pose_mean": pose.mean(0)}
    errors = {"Y": prediction.y_hat-y}
    if not total_only:
        g, e = truth["G"][q, load], truth["E"][q, load]
        r = truth["R"][episode.configs, repeat]
        errors.update(G=prediction.g_hat-g, E=prediction.e_hat-e, R=prediction.field.mean-r)
        errors["GE"] = errors["G"] + errors["E"]
        results["r_bias"] = errors["R"].mean(0)
        closure = np.abs(np.stack([y-g-e-r[episode.indices],
                                   errors["Y"]-errors["GE"]-errors["R"][episode.indices],
                                   prediction.y_hat-prediction.g_hat-prediction.e_hat-
                                   prediction.field.mean[episode.indices]]))
        results["closure_mae"] = closure.mean(1)
        results["closure_max"] = closure.max(1)
    for name, error in errors.items():
        results[name+"_mae"] = np.abs(error).mean(0)
        results[name+"_mse"] = (error**2).mean(0)
        results[name+"_norm"] = np.linalg.norm(error.reshape(-1, 2, 3), axis=2).mean(0)
    return results, pose
