# Model H: PhyJ-DGP (Physics-Informed Neural Hyper-Prior & Differentiable Joint GP Solver)

## Overview

`src/models/ger_phyj/` implements **Model H (PhyJ-DGP)**, a unified, morphology-conditioned, end-to-end differentiable physical-probabilistic architecture for multi-source robot pose error decomposition ($Y = G + E + R$).

### Four Core Architectural Modules
1. **Morphology-Conditioned Kinematic Graph Hyper-Prior (`robot_graph.py` — `KGHyperPrior`)**:
   - Runs 3-step bidirectional message passing once per robot on the static 8-node, 14-edge public kinematic chain graph (0.3 ms/robot; ~227K trainable parameters).
   - Dynamically predicts robot-specific structured geometric & elastic priors $(\mu_z(\mathcal{G}), \Sigma_z(\mathcal{G}))$ (including cross-joint compliance correlation), GP random-field kernel parameters $(\sigma_R(\mathcal{G}), \ell_R(\mathcal{G}))$, and learned discrepancy floors.
2. **Unified Hybrid Physics Basis (`basis.py`)**:
   - `full` & `no_orientation`: exact 48-dim left-trivialized geometric + gravity-elastic response basis.
   - `no_load`: preserves the full 42-dim geometric basis plus exact link self-weight elastic basis and unit-flange-load sensitivity basis (for configuration-dependent anisotropic unknown-load row covariance).
   - Vectorized differentiable $\mathrm{SE}(3)$ position map and exact $3\times 6$ Jacobian `chart_exp_position_and_jacobian`.
3. **Differentiable Unrolled Joint Gauss-Newton GP Solver (`solver.py` — `JointGPSolver`)**:
   - Exact float64 joint Gaussian posterior over $(z, R)$ with analytical marginalization of $z$ epistemic uncertainty into $R$'s predictive covariance.
   - Vectorized batched site-level eigendecomposition (`_partial_step`, zero Python loops) + $T$-step Unrolled Damped Gauss-Newton for nonlinear position-only observations (`no_orientation`) + smooth physical non-negativity on joint compliance.
4. **Online Support-Conditioned Empirical Bayes (`solver.py`)**:
   - Closed-form Inverse-Gamma conjugate amplitude calibration $\hat{\gamma}_R(S)$ using exact whitened support residuals and effective degrees of freedom $\nu_g = 3U - \mathrm{tr}(P^{-1}\Lambda_{\mathrm{mean}, g})$, followed by one fast refinement pass.

## Version & Storage Isolation Convention

- **Git branch**: `research/phyj-dgp-model-h-20261209` (isolated from `main` and `research/deep-learning-architecture-roadmap-20261205`).
- **Server code releases**: immutable `/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/<COMMIT_SHA>/`.
- **Server experiment artifacts** (never mixed with `deep_learning_formal/`):
  - `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/step1_baselines_v4/`
  - `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/v0_1_proto/`
  - Subsequent iterations use distinct `<version_id>` folders (e.g., `v0_2_full_train/`, `v0_3_allviews/`).
- **Local & GitHub lightweight reports**: `reports/model_h_phyj_dgp/`.
- **Data split boundary**: strictly Train (7,419) for fitting and Validation (2,120) for model selection; Test-ID (1,060) and Test-OOD (2,399) remain strictly sealed until final freeze and owner authorization.
