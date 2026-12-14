"""MO-LGP (v8): Morphology-Amortized Orthogonal Lie-Algebraic Gaussian Process.

Clean, non-stitched, mathematically self-consistent architecture:
- Exact Universal-Kriging cone-consistent epistemic covariance propagation (fixing missing P_qry term).
- Strict separation of intrinsic aleatoric repeatability Sigma_rep(q) from basis discrepancy Sigma_disc.
- Single-pass closed-form / unrolled SE(3) Laplace-GN solver (eliminating heuristic 2-pass Online EB
  and harmful small-sample chainless boundary subtraction).
- Clean single-factor ablation switches for rigorous scientific attribution.
"""
from __future__ import annotations

__version__ = "8.0.0"
