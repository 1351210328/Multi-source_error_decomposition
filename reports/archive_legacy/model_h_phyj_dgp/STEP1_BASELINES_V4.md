# Step 1 Baseline Benchmark (GP v4: C_v4 & D_v4 on Validation)

> **Purpose**: Establish true apples-to-apples Validation benchmarks for zero-neural-parameter physics models (`C_v4` and `D_v4`) upgraded to the sealed GP v4 (K1 ARD + A2 canonical geometry), before evaluating Model H (`PhyJ-DGP`).
> **Dataset**: Audited formal dataset `ger_v5_3_2_formal_repeat_shared_cb0c5719` (`Validation` only; `Test-ID` and `Test-OOD` remain strictly sealed).
> **Prerequisites**: `ger_frozen_20261206_v4_a2_geometry/prerequisites/main/` (`inputs.npz`, `graph.npz`, `reference.json`).
> **Environment**: Server `Ubuntu_4k`, Conda `genshin` (Python 3.12.9, NumPy 2.2.3, SciPy 1.15.2), 32 CPU workers.

## 1. Full 2,120 Validation Comparison (`full` view, budget 512)

| Model | `G_t` ↓ | `G_r` ↓ | `E_t` ↓ | `E_r` ↓ | `A_pos (mm)` ↓ | `A_rot (°)` ↓ | `A_R_t` ↓ | `A_joint_nll` ↓ | `A_cov95` (0.950) | `B_pos (mm)` ↓ | `B_joint_nll` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B (512d, 5ep, Phase 1) | 0.9310 | 0.89266 | 0.45456 | 0.33291 | 1.6933 | 0.05828 | 0.9111 | 0.7854 | 0.936 | 1.9169 | 0.8221 |
| E (512d, 5ep, Phase 1) | 0.7603 | 0.73167 | 0.35891 | 0.27191 | 1.3684 | 0.04766 | 0.8542 | 0.7597 | 0.943 | 1.6100 | 0.8202 |
| **C + GP v4** (0 neural) | 0.2210 | 0.06763 | 0.00727 | 0.00626 | 0.8446 | 0.00688 | 0.7177 | 0.5924 | 0.909 | 1.2503 | 0.8086 |
| **D + GP v4** (Joint, 0 neural) | 0.2210 | 0.06763 | 0.00727 | 0.00626 | 0.8446 | 0.00688 | 0.7177 | 0.5756 | **0.948** | 1.2503 | 0.8086 |
| G (512d GNN + Scheme C, Phase 1) | 0.2210 | 0.06763 | 0.00693 | 0.00612 | 0.8417 | 0.00679 | 0.7157 | 0.5627 | 0.926 | 1.2502 | 0.8078 |

### Key Diagnostic Findings
1. **Model G's 5M-parameter GNN added almost zero geometric accuracy** over 0-parameter `C_v4` / `D_v4` (`G_t = 0.2210` and `G_r = 0.06763` identical to 4–5 significant digits).
2. **Why `G (Scheme C)` beat `D_v4` on `A_joint_nll` (`0.5627` vs `0.5756`) while under-covering (`0.926` vs `0.948`)**: `D_v4` carries oversized global discrepancy variances (`phys.shared`, `phys.row`), whereas Scheme C re-fit residual variance specifically at budget 512 without full geometry-dependent epistemic covariance propagation.
3. **`D_v4` multi-budget and missing-view degradation** (424 Monitor Validation below) highlights severe failure in `no_orientation` and inability to retain geometric basis in `no_load`.

## 2. 424 Monitor Validation Multi-Budget & Multi-View (`D + GP v4`)

| View | Budget | `G_t` ↓ | `G_r` ↓ | `E_t` ↓ | `E_r` ↓ | `A_pos (mm)` ↓ | `A_rot (°)` ↓ | `A_R_t` ↓ | `A_joint_nll` ↓ | `A_cov95` | `B_pos (mm)` ↓ | `B_joint_nll` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full` | 32 | 0.3167 | 0.10755 | 0.05884 | 0.03476 | 1.0826 | 0.00986 | 0.8705 | 0.7342 | 0.942 | 1.3045 | 0.8128 |
| `full` | 128 | 0.2287 | 0.07176 | 0.02891 | 0.01741 | 0.8693 | 0.00739 | 0.7359 | 0.5973 | 0.947 | 1.2480 | 0.8045 |
| `full` | 512 | 0.2219 | 0.06834 | 0.00747 | 0.00644 | 0.8425 | 0.00687 | 0.7170 | 0.5695 | 0.946 | 1.2437 | 0.8030 |
| `no_orientation` | 32 | 0.6848 | 0.84241 | 0.25741 | 0.20282 | 1.1215 | 0.04863 | 0.8814 | 0.7724 | 0.940 | 1.3393 | 0.8157 |
| `no_orientation` | 128 | 0.6226 | 0.76945 | 0.19479 | 0.13404 | 0.8833 | 0.04199 | 0.7510 | 0.6980 | 0.942 | 1.2589 | 0.8113 |
| `no_orientation` | 512 | 0.6150 | 0.75954 | 0.12721 | 0.07670 | 0.8544 | 0.03960 | 0.7324 | 0.6849 | 0.941 | 1.2520 | 0.8106 |
| `no_load` | 32/128/512 | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* |

> *Note: Under `no_load`, legacy `C`/`D` discard the 42-dim geometric basis completely and fall back to V0 ridge (which achieved `G ≈ 0.991, E ≈ 0.682` in Round 1 and is absent from v4 `inputs.npz`). Model H retains the exact 42-dim geometric basis plus self-weight and unit-flange elastic bases natively.*
