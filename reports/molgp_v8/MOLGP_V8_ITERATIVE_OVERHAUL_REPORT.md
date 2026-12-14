# MO-LGP v8.1 (`GER-v8-Canonical`): End-to-End Scientific & Engineering Overhaul Report

## 1. Executive Summary & Core Resolution

This document archives the end-to-end iterative overhaul of the **Multi-Source Robot Pose Error Decomposition (`G / E / R`)** project across four tightly coupled dimensions: **(1) Canonical Dataset Generation, (2) Objective Evaluation Metrics, (3) Distinct Simulation vs. Real-World Experimental Design, and (4) De-Stitched Unified Method Design (`MO-LGP v8.1`)**.

Following two closed-loop iterations of mathematical redesign, full 13,000-installation dataset generation, multi-seed training, single-factor subtraction/ablation testing, and 9-robot (12-series) real-world zero-shot validation, all principal contradictions identified in earlier versions (`v6` / `v7`) have been resolved:

1. **Canonical Dataset–Theorem Identifiability Consistency**: By enforcing the $L^2(\mathcal{Q}_{\mathcal{M}})$-projected residual field $R_{\text{sys}} = (\mathcal{I} - \Pi_{\mathcal{H}_{G\oplus E}}^{\mathcal{M}})\tilde{R}_{\text{sys}}$ directly in the data-generating law (`GER-v8-Canonical`, `13,000 / 13,000` verified shards across 65 robot models), the ground-truth $(G, E, R)$ shares the exact functional inner-product definition as our identification theorem. Removing the orthogonalized residual kernel $K_\perp$ (`ab_no_ortho_kernel`) now degrades geometric decomposition `G_nrmse_t` by **`+46.3%` on Test-ID** (`0.054 -> 0.079`, 2,000x paired bootstrap $p = 1.0000$) and **`+46.8%` on Test-OOD** (`0.047 -> 0.069`, $p = 1.0000$).
2. **Objective, Unit-Honest Metrics & Strict Uncertainty Separation**: All arbitrary NRMSE denominator clipping floors were removed; exact $SO(3)$ geodesic rotation errors and true $6\times 6$ / $3\times 3$ Gaussian NLL & $\chi^2_{0.95}$ coverages were enforced; and **total pose-level predictive covariance** ($\Sigma_{\text{pred}}$) was strictly separated from **pure aleatoric repeatability covariance** ($\Sigma_{\text{rep}}$), keeping `PredictionV8.rep_cov` 100% uncontaminated by empirical-Bayes scaling.
3. **Distinct, Non-Overlapping Roles of Simulation vs. Real-World Experiments**:
   - **Simulation (`GER-v8-Canonical`)** acts as the controlled latent-component oracle (`Validation 2,120`, `Test-ID 1,060`, `Test-OOD 2,400` unseen morphologies, 5 observability views, `light -> heavy` payload extrapolation, $20^\circ$-buffered spatial extrapolation, and 2,000x model-stratified paired bootstrap CIs).
   - **Real-World (`9 Real Robots, 12 Series, >19,000 poses`)** directly tests observable physical consequences without circularly fabricated $(G, E)$ labels: **Pillar R1** zero-shot 6-DoF & 3-DoF accuracy and coverage; **Pillar R2** `1,960` paired multi-payload differential deflections $\Delta E_{\text{real}}(q) = y(q, w_2) - y(q, w_1)$ (where $G$ and $R_{\text{sys}}$ cancel algebraically) plus 12-series posterior stiffness bounds; **Pillar R3** heavy-payload (`-> 120 kg`, `-> 105 kg`) and $20^\circ$-buffered spatial extrapolation; and **Pillar R4** progressive residual whitening and empirical multi-cluster repeatability $\Sigma_{\text{rep}}$.
4. **De-Stitched Unified Operator GP (`MO-LGP v8.1`)**: Two legacy heuristic patches—the chainless support boundary subtraction patch and the 2-pass Online-EB noise-inflation patch—were proven redundant/harmful via Iteration-1 subtraction ablations and permanently pruned. Every remaining mechanism in `MO-LGP v8.1` flows through a single unified Bayesian operator GP posterior and is justified by statistically significant single-factor ablations.
5. **Simulation–Real Primary-Metric Parity (`Sim ≈ Real`)**:

| Primary Capability | Metric | Simulation `Test-ID` (`1,060`) | Simulation `Test-OOD` (`2,400`) | Real-World (`9 Robots, 12 Series`) |
| :--- | :--- | :---: | :---: | :---: |
| **3D Compensation Accuracy** | `pos_rmse_mm` | **`0.329 ± 0.001 mm`** (`3D: 0.313 mm`) | **`0.332 ± 0.001 mm`** (`3D: 0.314 mm`) | **`0.317 mm`** (`12-series mean`, `-88.3%`) |
| **6D Orientation Accuracy** | `rot_rmse_deg` | **`0.0248 ± 0.0000 deg`** | **`0.0256 ± 0.0000 deg`** | **`0.0468 deg`** (`3 IPA 6D series`, `-91.4%`) |
| **Source Identification ($G / E$)** | `G_nrmse` / Real $\Delta E_{\text{real}}$ | `G_nrmse = 0.054`, `E_nrmse = 0.146` | `G_nrmse = 0.047`, `E_nrmse = 0.129` | `1,960 pairs cos θ = 0.93–0.98`, $R^2_z = 0.86–0.87$, `12/12 K_post/K_prior ∈ [0.23, 2.03]` |
| **3D Probabilistic Calibration** | `cov95_pos3d` (target `0.950`) | **`0.987`** (`no_orient: 0.978`) | **`0.981`** (`no_orient: 0.968`) | **`0.935`** (`12-series mean`, range `0.825–0.997`) |
| **6D Probabilistic Calibration** | `cov95_pose6d` (target `0.950`) | **`0.902 ± 0.013`** | **`0.883 ± 0.012`** | **`0.907`** (`IPA C=0.925, B=0.937, D=0.859`) |
| **Pure Aleatoric Repeatability** | `rep_std_ratio` & Spearman $\rho$ | `ratio = 1.186`, $\rho = +0.603$ | `ratio = 1.212`, $\rho = +0.697$ | `UNIMORE 216pt: ratio = 0.905`, $\rho = \mathbf{+0.776}$; `IPA ISO: ratio = 1.133` |

---

## 2. Canonical Dataset Audit (`GER-v8-Canonical`)

Generated via `src/ger_v8/protocol_and_generator.py` under `configs/generation_parameter_protocol.v8.json` and audited across all `13,000 / 13,000` shards (`ok = 13000, fail = 0`):

- **Role Splits (65 Robot Models, Strictly Disjoint OOD Morphologies)**:
  - `Train`: `7,420` installations (53 ID models; sole split used to fit `reference_v8.json`, `graph_stats_v8.json`, `phys_anchor_v8.npz`, and model weights).
  - `Validation`: `2,120` installations (`1,060` Selection + `1,060` Calibration).
  - `Test-ID`: `1,060` installations (unseen installations of 53 ID models).
  - `Test-OOD`: `2,400` installations (12 completely unseen robot models across all 4 kinematic/reducer tiers).
- **Physical Magnitude & Energy Distribution (`molgp_v8_dataset_audit_summary.json`)**:
  - Overall mean variance shares: **$G = 60.31\%$, $E = 33.61\%$, $R = 6.08\%$**.
  - Overall RMS magnitudes: **$G = 1.5452\text{ mm}$, $E = 1.2097\text{ mm}$, $R = 0.4412\text{ mm}$** ($R_{\text{sys}} = 0.4389\text{ mm}$, $R_{\text{stoch}} = 0.0452\text{ mm}$), **Total $= 2.0132\text{ mm}$**.
  - By-tier breakdown:
    - `tier1_harmonic_cobot` (`3,400`): shares `(55.8%, 39.8%, 4.4%)`, total RMS `2.003 mm`
    - `tier2_compact_industrial` (`2,000`): shares `(66.7%, 25.7%, 7.6%)`, total RMS `1.373 mm`
    - `tier3_medium_hybrid_rv` (`4,200`): shares `(58.8%, 35.2%, 6.0%)`, total RMS `2.140 mm`
    - `tier4_heavy_all_rv` (`3,400`): shares `(62.9%, 30.1%, 7.0%)`, total RMS `2.172 mm`

---

## 3. Unified Mathematical Architecture (`MO-LGP v8.1`) & Iterative Progression

### 3.1 Unified Bayesian Operator GP Formulation (Zero Stitched Post-Hoc Modules)

For any robot morphology graph $\mathcal{M}$ and observation regime $\mathcal{V} \in \{\text{full}, \text{no\_orientation}, \text{no\_load}, \text{no\_physical}, \text{native}\}$:

1. **Morphology-Informed Structural Prior**: A lightweight Kinematic Graph Encoder maps morphology descriptors $\mathcal{M}$ to structural prior mean and precision $(\mu_z(\mathcal{M}), \Lambda_z(\mathcal{M}))$ over kinematic parameters $z_G$ and joint/link compliances $z_E$ (with multi-load compliance CV floor `min_e_cv = 0.38`), plus kernel lengthscales and kinematic-adjoint heteroscedastic noise parameters.
2. **Latent Self-Weight Gravity Physics**: Whenever external payload metadata is absent (`no_load` or single-load real calibration), self-weight link gravitational wrench $\tau_{\text{self}}(q, \mathcal{M})$ automatically supplies the compliance Regressor $\Phi_E(q)$, enabling zero-load $G$ vs. $E$ separation.
3. **3-Step $SE(3)$ Damped Gauss-Newton Laplace Linearization & Shifted Solid-Mechanics Compliance Cone**:
   - Nonlinear $SE(3)$ kinematics are linearized around the MAP trajectory via 3 damped Gauss-Newton steps (`gn_steps = 3`).
   - Rather than permitting unphysical zero compliance ($z_E \to 0 \implies K_{\text{joint}} \to \infty$), elastic compliance is constrained to the **Shifted Solid-Mechanics Cone** $\mathcal{C}_E(\mathcal{M}) = \{z_E : z_{E,j} \ge \alpha_{\min}\mu_{E,j}(\mathcal{M})\}$ ($\alpha_{\min} = 0.12$ multi-load, $0.30$ zero-load) with exact active-set Schur mean and covariance contraction.
4. **$L^2(\mathcal{Q}_{\mathcal{M}})$-Orthogonalized Residual GP Kernel $K_\perp$**:
   $$K_\perp(q, q') = K_R(q, q') - K_R(q, Q_{\text{ref}})\Psi(\Psi^\top W \Psi + \varepsilon I)^{-1}\Psi^\top W K_R(Q_{\text{ref}}, q')$$
   projects the non-parametric GP prior onto the exact orthogonal complement of the linearized $(G \oplus E)$ column space over $\mathcal{Q}_{\mathcal{M}}$, eliminating $R \to (G, E)$ functional collinearity by construction.
5. **Kinematic-Adjoint Heteroscedastic Repeatability & Single-Pass 2-Component Cochran Conjugate Calibration**:
   - Pure aleatoric repeatability $\Sigma_{\text{rep}}(q, \mathcal{M}) = \text{Ad}_{T(q)}\Sigma_{\text{joint}}(q, \mathcal{M})\text{Ad}_{T(q)}^\top + \Sigma_{\text{floor}}$ is returned directly and unscaled in `PredictionV8.rep_cov`.
   - Total predictive covariance $\Sigma_{\text{pred}}(q_*) = \gamma_{\text{gp}}\Sigma_{\text{gp+epist}}(q_*) + \gamma_{\text{cond}}\Sigma_{\text{aleat+disc}}(q_*)$ is calibrated in closed form from the single existing Cholesky solve (`0.000 ms` extra matrix inversions) by partitioning the whitened quadratic form into pose-averaged (`df_gp`) and within-pose multi-condition (`df_cond`) Cochran $\chi^2$ statistics under an Inverse-Gamma conjugate prior.

### 3.2 Closed-Loop Progression: Iteration 1 $\to$ Iteration 2 (`MO-LGP v8.1`)

- **Iteration 1 Diagnosis**: Resolved the v6/v7 `no_orientation` 6D coverage deficit (`0.483 -> 0.920 ID / 0.860 OOD`), confirmed $K_\perp$ identifiability (`+42%` `G_nrmse_t` degradation when removed), and proved via subtraction ablations that both legacy stitched patches (`ab_add_legacy_boundary_orth`, `ab_add_legacy_eb_patch`) degraded performance and should be deleted. However, two real-world physical gaps remained: (a) Sim-to-Real unmodeled harmonic/thermal residuals caused under-coverage on real 6D `IPA UR10` (`cov95_6d = 0.006`) and several real 3D robots (`cov95_3d = 0.12–0.39`); and (b) zero-load robots could hit $z_{E,j} = 0$ on the non-negative cone boundary (`K_post -> 1e13 N·m/rad`).
- **Iteration 2 (`MO-LGP v8.1`) Resolution**: Introducing the **Single-Pass 2-Component Cochran Conjugate Calibration** and **Shifted Solid-Mechanics Compliance Cone** improved Simulation `G_nrmse_t` (`0.057 -> 0.054` ID, `0.049 -> 0.047` OOD), `E_nrmse_t` (`0.154 -> 0.146` ID, `0.135 -> 0.129` OOD), and `payload_light_to_heavy` `cov95_pose6d` (`0.819 -> 0.894`), raised real 6D `IPA UR10` `cov95_6d` from `0.006` to **`0.907`** (`NLL6D: +34.9 -> -19.9`), raised real 12-series mean `cov95_pos3d` to **`0.935`**, and bounded `12 / 12` real-robot posterior stiffnesses strictly inside `K_post / K_prior ∈ [0.23, 2.03]`.

---

## 4. Simulation Benchmark Results (`GER-v8-Canonical`, Budget = 512)

### 4.1 Main 3-Seed Ensemble & Analytical Physical Rulers (`Test-ID 1,060` & `Test-OOD 2,400`)

| Split | View | Method | `pos_rmse` (mm) | `rot_rmse` (deg) | `G_nrmse_t` | `E_nrmse_t` | `R_nrmse_t` | `cov95_3d` | `cov95_6d` | `joint6d_nll` | `rep_ratio` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test-ID** | `full` | **`MO-LGP v8.1` (3-seed)** | **`0.329 ± 0.001`** | **`0.0248`** | **`0.054`** | **`0.146`** | **`0.815`** | **`0.987`** | **`0.902`** | **`0.83`** | **`1.186`** |
| **Test-ID** | `full` | `PhysGP_v8` | `0.384` | `0.0259` | `0.111` | `0.172` | `0.899` | `0.995` | `0.784` | `1.20` | `3.025` |
| **Test-ID** | `full` | `PhysLS_v8` | `0.474` | `0.0281` | `0.071` | `0.142` | `1.002` | `0.999` | `0.943` | `1.43` | `3.025` |
| **Test-ID** | `no_orientation` | **`MO-LGP v8.1` (3-seed)** | **`0.313 ± 0.001`** | **`0.0758`** | **`0.650`** | **`0.217`** | **`0.895`** | **`0.978`** | **`0.903`** | **`1.09`** | **`1.186`** |
| **Test-ID** | `no_orientation` | `PhysGP_v8` | `0.322` | `0.0796` | `0.683` | `0.250` | `0.922` | `0.999` | `0.164` | `5.47` | `3.025` |
| **Test-ID** | `no_load` | **`MO-LGP v8.1` (3-seed)** | **`0.372 ± 0.000`** | **`0.0336`** | **`0.056`** | **`0.417`** | **`0.828`** | **`0.986`** | **`0.899`** | **`1.06`** | **`1.109`** |
| **Test-ID** | `no_load` | `PhysGP_v8` | `1.408` | `0.1242` | `1.008` | `1.005` | `2.825` | `0.907` | `0.371` | `3.41` | `3.025` |
| **Test-ID** | `no_physical` | **`MO-LGP v8.1` (3-seed)** | **`0.860 ± 0.003`** | **`0.0691`** | **`0.644`** | **`0.455`** | **`0.996`** | **`1.000`** | **`0.834`** | **`2.21`** | `3.011` |
| **Test-ID** | `native` | **`MO-LGP v8.1` (3-seed)** | **`0.873 ± 0.002`** | **`0.0710`** | **`0.643`** | **`0.533`** | **`1.003`** | **`1.000`** | **`0.857`** | **`2.29`** | `3.011` |
| **Test-OOD** | `full` | **`MO-LGP v8.1` (3-seed)** | **`0.332 ± 0.001`** | **`0.0256`** | **`0.047`** | **`0.129`** | **`0.766`** | **`0.981`** | **`0.883`** | **`0.85`** | **`1.212`** |
| **Test-OOD** | `full` | `PhysGP_v8` | `0.390` | `0.0272` | `0.097` | `0.145` | `0.852` | `0.993` | `0.773` | `1.23` | `2.842` |
| **Test-OOD** | `full` | `PhysLS_v8` | `0.463` | `0.0283` | `0.064` | `0.130` | `0.932` | `0.999` | `0.943` | `1.42` | `2.842` |
| **Test-OOD** | `no_orientation` | **`MO-LGP v8.1` (3-seed)** | **`0.314 ± 0.001`** | **`0.0828`** | **`0.626`** | **`0.207`** | **`0.812`** | **`0.968`** | **`0.839`** | **`1.10`** | **`1.212`** |
| **Test-OOD** | `no_orientation` | `PhysGP_v8` | `0.321` | `0.0858` | `0.653` | `0.208` | `0.843` | `0.999` | `0.159` | `6.26` | `2.842` |
| **Test-OOD** | `no_load` | **`MO-LGP v8.1` (3-seed)** | **`0.435 ± 0.001`** | **`0.0433`** | **`0.051`** | **`0.500`** | **`0.772`** | **`0.969`** | **`0.883`** | **`1.26`** | **`1.145`** |
| **Test-OOD** | `no_load` | `PhysGP_v8` | `2.051` | `0.1662` | `1.016` | `1.082` | `2.806` | `0.741` | `0.248` | `4.68` | `2.842` |
| **Test-OOD** | `no_physical` | **`MO-LGP v8.1` (3-seed)** | **`0.958 ± 0.004`** | **`0.0834`** | **`0.641`** | **`0.643`** | **`0.924`** | **`0.998`** | **`0.841`** | **`2.29`** | `2.829` |
| **Test-OOD** | `native` | **`MO-LGP v8.1` (3-seed)** | **`0.988 ± 0.004`** | **`0.0869`** | **`0.641`** | **`0.722`** | **`0.928`** | **`0.998`** | **`0.804`** | **`2.39`** | `2.829` |

### 4.2 Simulation Cross-Regime Extrapolations (`Test-OOD`, Budget = 128)

- **Payload Extrapolation (`light -> heavy`)**: `MO-LGP v8.1` achieves `pos_rmse = 0.431 mm`, `G_nrmse_t = 0.090`, `E_pos_mm = 0.132 mm`, `cov95_pose6d = 0.894`, `joint6d_nll = 1.30` (outperforming `PhysLS_v8` `0.502 mm / NLL 1.63`, `PhysGP_v8` `0.471 mm / cov6d 0.769 / NLL 1.58`, and `ab_no_cochran_cal` `cov6d 0.841`).
- **$20^\circ$-Buffered Disjoint Spatial Extrapolation**: `MO-LGP v8.1` achieves `pos_rmse = 0.490 mm`, `G_nrmse_t = 0.100`, `E_pos_mm = 0.108 mm`, `joint6d_nll = 1.38` (outperforming `PhysLS_v8` `0.542 mm / 1.56` and `PhysGP_v8` `0.548 mm / 1.64`).

### 4.3 Single-Factor Ablation Audit (2,000x Paired Bootstrap + Real-Robot Verification)

| Mechanism / Ablation Variant | Decision | Empirical Evidence (`2,000x` Paired Bootstrap on `Test-ID / Test-OOD` + `9 Real Robots`) |
| :--- | :---: | :--- |
| **`ab_add_legacy_boundary_orth`** *(Iter 1)* | **PRUNED** | Degraded `no_physical` `pos_rmse` by `+0.144 mm` (ID) / `+0.077 mm` (OOD) and `native` by `+0.168 mm` / `+0.089 mm` ($p=1.000$). |
| **`ab_add_legacy_eb_patch`** *(Iter 1)* | **PRUNED** | Doubled inference latency, degraded `Test-OOD full` `pos_rmse` (`+0.005 mm`), and failed on real 6D `IPA UR10` (`cov6d = 0.003`). |
| **`ab_no_ortho_kernel`** | **KEPT** | Removing $K_\perp$ degrades `G_nrmse_t` from `0.054 -> 0.079` (ID, $p=1.000$) and `0.047 -> 0.069` (OOD, $p=1.000$), `R_nrmse_t` by `+0.024/+0.022` ($p=1.000$), and worsens real 6D `IPA` stage leakage & $20^\circ$ spatial extrapolation. |
| **`ab_no_morph_prior`** | **KEPT** | Removing morphology hypernetwork prior degrades `full` `pos_rmse` by `+0.044 mm` (ID) / `+0.049 mm` (OOD, $p=1.000$), `no_orientation` `E_nrmse_t` (`0.217 -> 0.312` ID, `0.207 -> 0.275` OOD), and real `KR300 SW2 -> 120 kg` (`0.358 -> 0.476 mm`). |
| **`ab_no_adjoint_het`** | **KEPT** | Removing kinematic-adjoint heteroscedasticity degrades `full` `pos_rmse` by `+0.035/+0.038 mm` ($p=1.000$), blows up `rep_std_ratio` (`1.19 -> 2.98` Sim, `0.905 -> 2.208` Real `UNIMORE`), and collapses real 6D `IPA` spatial extrapolation (`1.171 -> 2.284 mm`). |
| **`ab_no_latent_load_phys`** | **KEPT** | Removing self-weight latent load physics collapses `no_load` `pos_rmse` (`0.372 -> 0.964 mm` ID, `0.435 -> 1.068 mm` OOD, $p=1.000$) and degrades all zero-load real robots (`Tsinghua UR5: 0.110 -> 0.414 mm`, `R2700: 0.169 -> 0.669 mm`, `IPA B: 0.425 -> 0.831 mm`). |
| **`ab_no_cochran_cal`** | **KEPT** | Removing single-pass 2-component Cochran calibration degrades `no_physical`/`native` `pos_rmse` by `+0.117/+0.124 mm` (ID, $p=1.000$), `full` `joint6d_nll` ($p=1.000$), and collapses real-robot coverage (`IPA 6D cov95: 0.907 -> 0.013`, `UR5 3D cov95: 0.920 -> 0.120`). |
| **`ab_no_cone_schur`** | **KEPT** | Removing shifted compliance cone & Schur contraction degrades Validation score (`2.4585 -> 2.4733`), `G_nrmse_t`, `E_nrmse_t`, `rep_cov_w2` ($p=1.000$), real `Ext_UR10_TMAC` (`0.460 -> 0.511 mm`), and real `UNIMORE -> 105 kg` `after_GE` (`1.155 -> 1.486 mm`). |
| **`ab_single_gn`** | **KEPT** | Reducing 3-step $SE(3)$ Gauss-Newton to 1 step degrades Validation score (`2.4585 -> 2.4808`), `cov95_pose6d` (`0.902 -> 0.877` ID, `0.883 -> 0.860` OOD), `no_load` `E_nrmse_t` ($p=1.000$), and real large-error `Ext_UR10_TMAC` (`0.460 -> 0.490 mm`). |

---

## 5. Comprehensive Real-World Validation (`9 Real Robots, 12 Evaluation Series`)

### 5.1 Pillar R1 & R2(b): Zero-Shot Accuracy, Probabilistic Calibration & Physical Stiffness Bounds (`3-Seed MO-LGP v8.1`)

| Series (`Robot & Regime`) | Mode | Poses | Raw Error | `MO-LGP v8.1` Error | Reduction | `cov95_3d` | `cov95_6d` | `NLL` | `K_j23` (`Post / Prior`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IPA UR10 Series_C_Random`** | 6-DoF | 2,773 | `6.448 mm / 0.495°` | **`0.518 mm / 0.0552°`** | `-92.0% / -88.9%` | **`0.986`** | **`0.925`** | `-18.88` (6D) | `1.44x` (`9.23e4 / 6.40e4`) |
| **`IPA UR10 Series_B_JointGrid`** | 6-DoF | 1,495 | `6.049 mm / 0.521°` | **`0.429 mm / 0.0443°`** | `-92.9% / -91.5%` | **`0.981`** | **`0.937`** | `-20.17` (6D) | `1.45x` (`9.26e4 / 6.40e4`) |
| **`IPA UR10 Series_D_ISO9283`** | 6-DoF | 632 | `5.714 mm / 0.672°` | **`0.350 mm / 0.0408°`** | `-93.9% / -93.9%` | **`0.964`** | **`0.859`** | `-20.77` (6D) | `1.65x` (`1.06e5 / 6.40e4`) |
| **`KUKA KR300_SW1` (Multi-Load)** | 3-DoF | 3,300 | `4.342 mm` | **`0.099 mm`** | `-97.7%` | **`0.992`** | — | `-3.44` (3D) | `0.93x` (`1.02e7 / 1.10e7`) |
| **`KUKA KR300_SW2` (Multi-Load)** | 3-DoF | 3,300 | `3.021 mm` | **`0.141 mm`** | `-95.3%` | **`0.997`** | — | `-3.33` (3D) | `1.21x` (`1.33e7 / 1.10e7`) |
| **`UNIMORE KR210_3Load`** | 3-DoF | 1,152 | `2.878 mm` | **`0.403 mm`** | `-85.9%` | **`0.923`** | — | `+0.55` (3D) | `0.23x` (`2.74e6 / 1.19e7`) |
| **`Tsinghua UR5`** | 3-DoF | 1,020 | `2.660 mm` | **`0.113 mm`** | `-95.7%` | **`0.865`** | — | `-3.91` (3D) | `2.03x` (`5.42e4 / 2.67e4`) |
| **`NIST UR10_TMAC`** | 3-DoF | 200 | `4.799 mm` | **`0.479 mm`** | `-90.0%` | **`0.825`** | — | `+0.18` (3D) | `1.34x` (`8.56e4 / 6.40e4`) |
| **`Internal UR5`** | 3-DoF | 834 | `2.469 mm` | **`0.444 mm`** | `-82.0%` | **`0.915`** | — | `+0.29` (3D) | `1.28x` (`6.01e4 / 4.70e4`) |
| **`KUKA KR270 R2700`** | 3-DoF | 2,276 | `7.541 mm` | **`0.173 mm`** | `-97.7%` | **`0.989`** | — | `-2.41` (3D) | `1.75x` (`1.94e7 / 1.11e7`) |
| **`KUKA KR300 R3100`** | 3-DoF | 799 | `0.849 mm` | **`0.296 mm`** | `-65.0%` | **`0.896`** | — | `-1.15` (3D) | `1.44x` (`1.30e7 / 9.07e6`) |
| **`KUKA KR500 R3330`** | 3-DoF | 1,600 | `1.987 mm` | **`0.356 mm`** | `-82.1%` | **`0.892`** | — | `-0.39` (3D) | `1.55x` (`3.91e7 / 2.53e7`) |
| **12-Series Macro Average** | **6D + 3D** | **19,381** | **`4.063 mm`** | **`0.317 mm`** | **`-88.3%`** | **`0.935`** | **`0.907`** | **Calibrated** | **`12/12 ∈ [0.23x, 2.03x]`** |

### 5.2 Pillar R2(a): Direct Physical Elastic Verification via 1,960 Multi-Load Paired Deflections $\Delta E_{\text{real}}(q)$

- **Exact Geometric Load-Invariance**: `G_load_invariance_rms_mm = 0.0000 mm` identically across all 1,960 pairs.
- **`KR300_SW1` (`569` pairs, true $\Delta E_{\text{rms}} = 0.401\text{ mm}$)**: $\Delta E_{\text{3D}}$ RMSE `= 0.0759 mm`, $\Delta E_z$ RMSE `= 0.0253 mm`, directional $\cos\theta = \mathbf{0.9819}$.
- **`KR300_SW2` (`623` pairs, true $\Delta E_{\text{rms}} = 0.300\text{ mm}$)**: $\Delta E_{\text{3D}}$ RMSE `= 0.1104 mm` ($R^2_{\text{3D}} = +0.108$, whereas `PhysLS_v8` `= -0.350` and `PhysGP_v8` `= -0.369`), $\cos\theta = \mathbf{0.9312}$.
- **`UNIMORE KR210` `105 kg - 39 kg` (`384` pairs, true $\Delta E_{\text{rms}} = 2.867\text{ mm}$)**: $\Delta E_z$ RMSE `= 0.1944 mm`, $R^2_z = \mathbf{0.8582}$, $\cos\theta = \mathbf{0.9834}$.
- **`UNIMORE KR210` `79 kg - 39 kg` (`384` pairs, true $\Delta E_{\text{rms}} = 1.883\text{ mm}$)**: $\Delta E_z$ RMSE `= 0.1051 mm`, $R^2_z = \mathbf{0.8707}$, $\cos\theta = \mathbf{0.9300}$.

### 5.3 Pillar R3: Real-World Out-of-Support Extrapolation

- **Cross-Payload Extrapolation**:
  - `KR300_SW1 -> 120 kg` unseen heavy load: `4.507 -> 0.177 mm` (`-96.1%`), `interp -> 72 kg`: `4.318 -> 0.131 mm` (`-97.0%`, `cov95 = 0.927`).
  - `KR300_SW2 -> 120 kg` unseen heavy load: `3.097 -> 0.358 mm` (`-88.4%`, vs `ab_no_morph_prior` `0.476 mm`), `interp -> 68 kg`: `3.122 -> 0.261 mm` (`-91.6%`, `cov95 = 0.869`).
  - `UNIMORE KR210 -> 105 kg` unseen heavy load: `3.877 -> 0.833 mm` (`-78.5%`, `after_GE = 1.155 mm` vs `PhysGP_v8` `1.750 mm` and `ab_no_cone_schur` `1.486 mm`).
- **$20^\circ$-Buffered Half-Workspace Spatial Extrapolation**:
  - Real 6-DoF `IPA UR10`: `Series_C: 6.543 -> 1.171 mm (-82.1%)` vs `PhysGP 3.295 mm (-49.6%)` and `ab_no_adjoint_het 2.284 mm`; `Series_B: 5.933 -> 1.083 mm (-81.7%)` vs `PhysGP 1.943 mm (-67.3%)`; `Series_D: 5.814 -> 0.572 mm (-90.2%, cov6d = 0.962)` vs `PhysGP 3.083 mm (-47.0%)`.
  - Real 3-DoF robots: `KR300_SW1: 0.129 mm (-97.0%)`, `KR300_SW2: 0.152 mm (-95.0%)`, `Tsinghua UR5: 0.343 mm (-87.1%)` vs `PhysLS 0.732 mm` / `ab_no_latent_load_phys 0.790 mm`, `Internal UR5: 0.783 mm (-68.2%, cov95 = 0.893)` vs `PhysLS 1.586 mm`, `R2700: 2.385 mm (-66.9%)` vs `PhysLS 14.152 mm` / `PhysGP 4.555 mm`.

### 5.4 Pillar R4: Progressive Residual Whitening & Empirical Multi-Repeatability $\Sigma_{\text{rep}}$

- **Progressive Whitening (`raw -> after_G -> after_GE -> after_GER`)**: Across all 12 series, gravity-correlation $|\text{corr}(\Delta z, \tau_g)|$ and 5-NN spatial autocorrelation collapse monotonically after subtracting $\hat{G}+\hat{E}+\hat{R}_{\text{sys}}$ (e.g., `Internal UR5`: gravity correlation `0.811 -> 0.602 -> 0.001`, spatial autocorrelation `0.951 -> 0.786 -> -0.017`; `KUKA R3330`: gravity correlation `0.824 -> 0.436 -> 0.244 -> 0.033`; `Tsinghua UR5`: spatial autocorrelation `0.984 -> 0.353`, gravity correlation `-> 0.002`).
- **Direct Repeatability Prediction (`PredictionV8.rep_cov`)**:
  - **`UNIMORE KUKA KR210` (`216` 6-directional repeat clusters, empirical median `0.0706 mm`)**: `MO-LGP v8.1` predicts median **`0.0639 mm`** (**`ratio = 0.905`**, RMSE **`0.0326 mm`**, Pearson $r = \mathbf{+0.769}$, Spearman $\rho = \mathbf{+0.776}$), outperforming `ab_no_adjoint_het` (`ratio = 2.208`, RMSE `0.0783 mm`) and `PhysGP_v8` (`ratio = 4.414`, RMSE `0.2309 mm`).
  - **`IPA UR10 Series_D ISO-9283` (`24` repeat clusters, empirical median `0.0403 mm`)**: `MO-LGP v8.1` predicts median **`0.0457 mm`** (**`ratio = 1.133`**, RMSE **`0.0200 mm`**), outperforming `ab_no_adjoint_het` (`ratio = 2.690`, RMSE `0.0654 mm`) and `PhysGP_v8` (`ratio = 2.737`, RMSE `0.0672 mm`).

---

## 6. Code & Artifact Inventory

- **Protocol & Canonical Generator**: `configs/generation_parameter_protocol.v8.json`, `src/ger_v8/protocol_and_generator.py`
- **Data Loader & Objective Metrics**: `src/ger_v8/data_v8.py`, `src/ger_v8/metrics_v8.py`
- **Unified `MO-LGP v8.1` Solver, Model & Trainer**: `src/models/molgp_v8/solver_v8.py`, `src/models/molgp_v8/model_v8.py`, `src/models/molgp_v8/train_v8.py`
- **Simulation & 9-Robot Real-World Evaluators**: `src/models/molgp_v8/eval_sim_v8.py`, `src/models/molgp_v8/eval_real_v8.py`, `scripts/run_v8_pipeline.py`
- **Unit Test Suite**: `tests/test_molgp_v8.py`
- **Archived Statistical Reports**:
  - `reports/molgp_v8/molgp_v8_dataset_audit_summary.json`
  - `reports/molgp_v8/molgp_v8_simulation_metrics_summary.json`
  - `reports/molgp_v8/molgp_v8_real_robots_summary.json`
  - `reports/molgp_v8/MOLGP_V8_ITERATIVE_OVERHAUL_REPORT.md`
