"""D: joint response/field posterior and private row-level diagnostics."""
import numpy as np

from src.models.ger_physics.model import EpisodeResult, PhysicsModel
from src.models.ger_physics.response import GEOMETRY


class JointEpisode(EpisodeResult):
    def uncertainty(self, task, rows):
        """Return G/E, G/E–R and total covariance for a small subset of query load rows."""
        rows = np.asarray(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(rows) == 0
                or (rows < 0).any() or (rows >= len(self.indices)).any()):
            raise ValueError("Expected valid query row indices")
        field = self.posterior.field(task, True)
        configs, inverse = np.unique(self.indices[rows], return_inverse=True)
        axes = (6 * inverse[:, None] + np.arange(6)).ravel()
        r_cov = field.covariance(configs)[np.ix_(axes, axes)]
        if self.design is None:
            return {"fallback": True, "r_cov": r_cov}
        design = self.design[rows]
        raw = np.zeros((len(rows), 12, design.shape[-1]))
        raw[:, :6, :GEOMETRY] = design[:, :, :GEOMETRY]
        raw[:, 6:, GEOMETRY:] = design[:, :, GEOMETRY:]
        response = (self.mixing.T @ raw) @ self.posterior.z_root
        stacked = response.reshape(12 * len(rows), -1)
        total = (response[:, :6] + response[:, 6:]).reshape(6 * len(rows), -1)
        propagated = (field.correction[:, self.indices[rows]] * field.kernel.scale).reshape(
            len(self.posterior.mean), -1)
        cross = -total @ propagated
        return {"fallback": False, "r_cov": r_cov, "ge_cov": stacked @ stacked.T,
                "ge_r_cross": -stacked @ propagated,
                "y_cov": total @ total.T + r_cov + cross + cross.T}


class JointModel(PhysicsModel):
    joint_inference = True
    result_type = JointEpisode
