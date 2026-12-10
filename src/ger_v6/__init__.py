"""GER-v6 physical multi-source robot pose error generation and unified evaluation suite.

Upgrades over v5.3.2:
1. Top-level realistic G/E/R variance hierarchy (~65% G : ~28% E : ~7% R) matching industrial
   calibration benchmarks and real robot error statistics without artificial rescaling.
2. R (Option R-B): Installation-unique configuration-conditioned heteroscedastic distribution-
   parameter field q -> (mu_R(q), Sigma_R(q)), smooth over joint space, with independent draws
   on every physical arrival (q_i, load_l, repeat_k) and unified probabilistic evaluation.
3. G: Complete 48-DoF rigid kinematic tolerances restoring joint mastering zero-offsets (Delta q_0),
   axial link length tolerances (Delta d_i), tool flange offsets, and base registration residuals.
4. E: Literature-grounded 4-tier joint stiffness hierarchy across 65 robots, [0% - 80%] 8-load
   industrial payload envelope, and smooth hyperbolic-tangent lost-motion (gearbox deadzone)
   quasi-static equilibrium solver with full SE(3) 4-state Shapley closure.
"""
from __future__ import annotations

__version__ = "6.0.0"
