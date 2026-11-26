"""Combine two measured sources of support-repeat dispersion without counting the same residual twice."""
import torch

from .acquisition_evidence import support_variance as method_variance
from .feedback_evidence import support_variance as feedback_variance


def support_variance(support, reference):
    primary, acquisition = method_variance(support, reference)
    feedback, joint = feedback_variance(support, reference)
    evidence = dict(acquisition)
    evidence["measurement_metadata_active"] = bool(acquisition["active"])
    evidence["feedback"] = joint
    evidence["active"] = bool(acquisition["active"] or joint["active"])
    if not joint["active"]:
        return primary, evidence
    if not acquisition["active"]:
        return feedback, evidence
    # Both estimate extra dispersion of the *same* measured positions. No independence
    # has been established between instrument identity and feedback dispersion.
    return torch.maximum(primary, feedback), evidence

