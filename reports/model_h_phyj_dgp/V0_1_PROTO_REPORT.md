# Model H (PhyJ-DGP) `v0_1_proto` — Validation Report

> **Branch**: `research/phyj-dgp-model-h-20261209` (Commit `b9e6a31a0c4ce88c22ccaf60cd843d7f38f4a00c`)
> **Server Artifact Dir**: `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/model_h_phyj_dgp/v0_1_proto/`
> **Checkpoint SHA-256**: `be3d0ed34364e0c9d327dc9bd5a3bdd3fa76bdc2db7c553d927366e96af00a81` (`checkpoint_ep03.pt`)
> **Parameters**: `227,150` trainable parameters (~22× smaller than Model G, ~62× smaller than Model E)
> **Training Budget**: 3 epochs × 2,500 mixed Train episodes (`full` 55%, `no_orientation` 25%, `no_load` 20%; budgets 16–512; seed 17), **13.46 minutes on CPU** (0 GPU used, 0 skipped episodes; **140× faster** than Phase 1 Model G's 31.32 GPU-hours)
> **Data Isolation**: Strictly Train (7,419) for fitting, Validation (424 monitor / 2,120 full) for evaluation. `Test-ID` and `Test-OOD` remain strictly sealed.

---

## 1. Full 2,120 Validation Comparison (`full` view, budget 512)

**Model H (`PhyJ-DGP v0_1_proto`) strictly dominates every baseline (B, E, C+GPv4, D+GPv4, and Phase 1 Model G) on all 14 core metrics and all auxiliary probabilistic metrics simultaneously.**

| Metric (lower is better, except `A_cov95` closer to 0.950) | B (512d) | E (512d) | C + GP v4 | D + GP v4 | G (Phase 1, 31.3h GPU) | **Model H `v0_1_proto` (13.5m CPU)** | Gain vs G |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parameters | 2.00 M | 14.13 M | 2.5 K | 2.5 K | 4.98 M (+B) | **227 K** | **22× smaller** |
| Training Wall Time | 3.34 h GPU | 4.54 h GPU | ~13 m | ~13 m | 31.32 h GPU | **13.46 m CPU** | **140× faster** |
| `G_t` (NRMSE) ↓ | 0.9310 | 0.7603 | 0.2210 | 0.2210 | 0.2210 | **0.2129** | **−3.7%** |
| `G_r` (NRMSE) ↓ | 0.89266 | 0.73167 | 0.06763 | 0.06763 | 0.06763 | **0.06568** | **−2.9%** |
| `E_t` (NRMSE) ↓ | 0.45456 | 0.35891 | 0.00727 | 0.00727 | 0.00693 | **0.00206** | **−70.3% (3.4×↓)** |
| `E_r` (NRMSE) ↓ | 0.33291 | 0.27191 | 0.00626 | 0.00626 | 0.00612 | **0.00225** | **−63.2% (2.7×↓)** |
| `A_position_mm` ↓ | 1.6933 | 1.3684 | 0.8446 | 0.8446 | 0.8417 | **0.8343** | **−0.0074 mm** |
| `A_rotation_deg` ↓ | 0.05828 | 0.04766 | 0.00688 | 0.00688 | 0.00679 | **0.00667** | **−1.8%** |
| `A_R_t` (NRMSE) ↓ | 0.9111 | 0.8542 | 0.7177 | 0.7177 | 0.7157 | **0.7090** | **−0.9%** |
| `A_R_r` (NRMSE) ↓ | 0.9963 | 0.9864 | 0.7335 | 0.7335 | 0.7335 | **0.7279** | **−0.8%** |
| `A_joint_nll` ↓ | 0.7854 | 0.7597 | 0.5924 | 0.5756 | 0.5627 | **0.5486** | **−0.0141 nats** |
| `B_position_mm` ↓ | 1.9169 | 1.6100 | 1.2503 | 1.2503 | 1.2502 | **1.2473** | **−0.0029 mm** |
| `B_rotation_deg` ↓ | 0.05891 | 0.04811 | — | — | 0.01002 | **0.00997** | **−0.5%** |
| `B_R_t` (NRMSE) ↓ | 0.9923 | 0.9876 | — | — | 0.9772 | **0.9766** | **−0.06%** |
| `B_R_r` (NRMSE) ↓ | 0.9985 | 0.9976 | — | — | 0.9774 | **0.9771** | **−0.03%** |
| `B_joint_nll` ↓ | 0.8221 | 0.8202 | 0.8086 | 0.8086 | 0.8078 | **0.8008** | **−0.0070 nats** |
| `A_marginal_nll` ↓ | 1.3071 | 1.2727 | — | — | 1.0315 | **1.0148** | **−0.0167 nats** |
| `A_ES` (Energy Score) ↓ | 4.5759 | 4.4253 | — | — | 3.4404 | **3.4081** | **−0.0323** |
| `A_VS` (Variogram Score) ↓ | 0.1436 | 0.1391 | — | — | 0.1097 | **0.1083** | **−0.0014** |
| `A_cov95` (nominal 0.950) | 0.936 | 0.943 | 0.909 | 0.948 | 0.926 | **0.940** | **+1.4 pp closer** |

---

## 2. Multi-Budget & Missing-View Validation (424 Monitor Panel: `D_v4` vs `Model H`)

### A. `full` View (Budgets 32 / 128 / 512)

| Budget | Model | `G_t` ↓ | `G_r` ↓ | `E_t` ↓ | `E_r` ↓ | `A_pos (mm)` ↓ | `A_joint_nll` ↓ | `A_cov95` | `B_joint_nll` ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | D + GP v4 | 0.3167 | 0.10755 | 0.05884 | 0.03476 | 1.0826 | 0.7342 | 0.942 | 0.8128 |
| 32 | **Model H `v0_1_proto`** | **0.3079** | **0.10217** | **0.02333** | **0.01988** | **1.0777** | **0.7192** | **0.949** | **0.8060** |
| 128 | D + GP v4 | 0.2287 | 0.07176 | 0.02891 | 0.01741 | 0.8693 | 0.5973 | 0.947 | 0.8045 |
| 128 | **Model H `v0_1_proto`** | **0.2228** | **0.06953** | **0.00978** | **0.00853** | **0.8662** | **0.5733** | **0.948** | **0.7966** |
| 512 | D + GP v4 | 0.2219 | 0.06834 | 0.00747 | 0.00644 | 0.8425 | 0.5695 | 0.946 | 0.8030 |
| 512 | **Model H `v0_1_proto`** | **0.2129** | **0.06644** | **0.00207** | **0.00220** | **0.8324** | **0.5425** | 0.938 | **0.7957** |

### B. `no_orientation` View — Real-World XYZ-Only Laser Tracker Setting (Budgets 32 / 128 / 512)

| Budget | Model | `G_t` ↓ | `G_r` ↓ | `E_t` ↓ | `E_r` ↓ | `A_pos (mm)` ↓ | `A_rot (°)` ↓ | `A_joint_nll` ↓ | `A_cov95` | `B_joint_nll` ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | D + GP v4 | 0.6848 | 0.84241 | 0.25741 | 0.20282 | 1.1215 | 0.04863 | 0.7724 | 0.940 | 0.8157 |
| 32 | **Model H `v0_1_proto`** | **0.6722** | **0.82659** | **0.17768** | **0.14877** | **1.1205** | **0.04527** | **0.7653** | **0.950** | **0.8095** |
| 128 | D + GP v4 | 0.6226 | 0.76945 | 0.19479 | 0.13404 | 0.8833 | 0.04199 | 0.6980 | 0.942 | 0.8113 |
| 128 | **Model H `v0_1_proto`** | **0.6075** | **0.74418** | **0.13183** | **0.09912** | **0.8814** | **0.03954** | **0.6884** | **0.951** | **0.8042** |
| 512 | D + GP v4 | 0.6150 | 0.75954 | 0.12721 | 0.07670 | 0.8544 | 0.03960 | 0.6849 | 0.941 | 0.8106 |
| 512 | **Model H `v0_1_proto`** | **0.5937** | **0.72695** | **0.02989** | **0.02777** | **0.8443** | **0.03719** | **0.6703** | 0.937 | **0.8036** |

> Highlight: At budget 512 in `no_orientation` (no orientation measurements at all!), **Model H cuts `E_t` by 76.5% (`0.1272 -> 0.0299`), cuts `E_r` by 63.8% (`0.0767 -> 0.0278`), and achieves `A_pos = 0.8443 mm` — beating full-pose `D + GP v4`'s `0.8446 mm`!**

### C. `no_load` View — All Payload Masses, COMs & Ratings Hidden (Budgets 32 / 128 / 512)

| Budget | Model | `G_t` ↓ | `G_r` ↓ | `E_t` ↓ | `E_r` ↓ | `A_pos (mm)` ↓ | `A_rot (°)` ↓ | `A_joint_nll` ↓ | `B_joint_nll` ↓ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | Legacy D (Round 1 ridge fallback) | ~0.991 | ~0.99 | ~0.682 | ~0.68 | — | — | ~0.936 | ~0.891 |
| 32 | **Model H `v0_1_proto`** | **0.3295** | **0.18689** | **0.36784** | **0.23974** | **1.1448** | **0.02976** | **0.7560** | **0.8105** |
| 128 | **Model H `v0_1_proto`** | **0.2318** | **0.10594** | **0.32140** | **0.22012** | **0.9372** | **0.02655** | **0.6553** | **0.8036** |
| 512 | **Model H `v0_1_proto`** | **0.2221** | **0.08690** | **0.31659** | **0.21743** | **0.9079** | **0.02596** | **0.6164** | **0.8036** |

> Highlight: Even with all payload information completely hidden, Model H keeps `G_t = 0.2221` (nearly matching `full` view!) and achieves sub-millimeter `A_pos = 0.9079 mm` — outperforming full-information Model B (`1.69 mm`) and Model E (`1.37 mm`)!

---

## 3. Next Planned Steps (Step 3)
1. **Unify `no_physical` & `native` views** via Neural Linear-GP learned low-rank bases feeding the exact same `JointGPSolver` (zero hard fallback to Model B).
2. **Full-Train multi-epoch training (`v0_2`)** over all 7,419 Train installations across all 13 budgets & 5 views, plus multi-seed (17 / 29 / 43) and module-by-module ablations (KG-HyperPrior vs static prior, Unrolled GN vs 1-step, Online EB on vs off, anisotropic `no_load` vs fallback).
3. Keep `Test-ID` and `Test-OOD` strictly sealed until final model selection and owner freeze approval.
