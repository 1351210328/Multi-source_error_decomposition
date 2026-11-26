# Four full-training source-marginal experiments

With 433 development installations and all six support budgets, the strongest new decision head did not improve the frozen v6 incumbent. Each of the four models saw all 6,024,995 training records in each of 16 epochs. The acceptance interval was exactly ±0.158004 mm per source world coordinate. This experiment opened only training and development query labels.

| Fit | Best checkpoint | Development pooled success |
|---|---|---:|
| pair_401 | pair_401_e03_g12 | 67.70912% |
| pair_1301 | pair_1301_e03_g12 | 67.74298% |
| mixture_401 | mixture_401_e03_g12 | 67.72667% |
| mixture_1301 | mixture_1301_e03_g12 | 67.43529% |

The table used the registered training cache precision for comparing all 36 snapshots and margins. The following counts independently use the original float64 simulator targets.

| Frozen model | Hits | Trials | Overall | Installation | Joint | Payload | Unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Released v6 | 42,403,198 | 62,329,320 | 68.030901% | 62.4316% | 83.2701% | 93.8378% | 32.5842% |
| Strongest trained pair head | 42,223,733 | 62,329,320 | 67.742971% | 61.8739% | 83.0623% | 93.9249% | 32.1109% |

| Available-support records | v6 | Strongest trained candidate |
|---:|---:|---:|
| 8 | 61.80624% | 61.60969% |
| 16 | 64.65748% | 64.49970% |
| 32 | 67.29516% | 67.09225% |
| 64 | 69.57549% | 69.24052% |
| 128 | 72.04020% | 71.63644% |
| 256 | 72.81085% | 72.37921% |

| Prespecified input visibility condition | v6 | Strongest trained candidate |
|---|---:|---:|
| full | 86.24585% | 86.24585% |
| load_hidden | 84.86169% | 84.86902% |
| mixed | 54.49498% | 53.87239% |
| orientation_hidden | 85.20639% | 85.20639% |
| position_only | 47.14287% | 46.83577% |
| scene_hidden | 55.48944% | 54.77915% |

The strongest fitted decision improved payload-coordinate success slightly, with losses for installation, joint and unknown position sources. All 36 new snapshot/margin variants scored below v6. Both 128- and 256-support subsets can exceed 70% individually; the registered 70% criterion uses all six support budgets.

head/release/best.pt is byte-identical to the previous v6 checkpoint. research_candidate/best.pt and its adjacent code directory load the actual strongest fitted model, including its selected margin. exact_development.json includes exact counts and the maximum registered source-coordinate change on every protected coordinate (zero). selection.json includes results for every candidate, budget and input profile. Neither of these new heads was used to select a model on an independent test or adopted for deployment.
