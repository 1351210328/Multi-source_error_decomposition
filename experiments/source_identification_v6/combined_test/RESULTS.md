# Frozen synthetic test of the combined world-frame estimator

427 held-out installations of 41 represented robot types. There are 855,965 distinct observation records. Six nested support budgets yield 5,135,790 query evaluations per method. Records from the same installation include repeated arrivals and load variants. The mixed visibility profiles and support layout follow the existing test protocol at seed 701199. Every branch was frozen before opening this combined test. The incumbent and missing-load estimators have previously been scored on these same held-out installations.

Each position component must fall within 0.1580035493562464 mm. The four-source axis rate averages XYZ axes. The 12-condition rate requires four sources on all three axes of the same query. Total residual mean and RMS refer to the Euclidean length of the three-dimensional residual.

| Support | Method | Mean mm | RMS mm | 4 sources / same axis % | All 12 % | Unknown / axis % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | v5 | 0.785840 | 1.130268 | 24.974 | 7.353 | 32.130 |
| all | v6, frozen total | 0.785840 | 1.130268 | 25.295 | 7.475 | 32.125 |
| all | v6 plus continuous field | 0.774581 | 1.119378 | 26.037 | 8.185 | 32.868 |
| 8 | v5 | 1.217042 | 1.619112 | 14.232 | 1.703 | 21.736 |
| 8 | v6, frozen total | 1.217042 | 1.619112 | 14.567 | 1.790 | 21.685 |
| 8 | v6 plus continuous field | 1.192897 | 1.594645 | 15.326 | 2.133 | 22.444 |
| 16 | v5 | 0.981417 | 1.313861 | 18.120 | 3.148 | 25.576 |
| 16 | v6, frozen total | 0.981417 | 1.313861 | 18.537 | 3.276 | 25.514 |
| 16 | v6 plus continuous field | 0.969018 | 1.300425 | 19.044 | 3.598 | 26.021 |
| 32 | v5 | 0.807413 | 1.108065 | 22.715 | 5.240 | 29.960 |
| 32 | v6, frozen total | 0.807413 | 1.108065 | 23.156 | 5.413 | 29.969 |
| 32 | v6 plus continuous field | 0.801834 | 1.105181 | 23.583 | 5.750 | 30.396 |
| 64 | v5 | 0.665265 | 0.940292 | 27.298 | 8.065 | 34.734 |
| 64 | v6, frozen total | 0.665265 | 0.940292 | 27.787 | 8.313 | 34.806 |
| 64 | v6 plus continuous field | 0.658500 | 0.935747 | 28.436 | 9.019 | 35.455 |
| 128 | v5 | 0.542319 | 0.800329 | 32.689 | 12.172 | 39.444 |
| 128 | v6, frozen total | 0.542319 | 0.800329 | 32.867 | 12.267 | 39.459 |
| 128 | v6 plus continuous field | 0.533139 | 0.794373 | 33.872 | 13.479 | 40.465 |
| 256 | v5 | 0.501586 | 0.751528 | 34.793 | 13.791 | 41.333 |
| 256 | v6, frozen total | 0.501586 | 0.751528 | 34.854 | 13.791 | 41.320 |
| 256 | v6 plus continuous field | 0.492098 | 0.745630 | 35.961 | 15.129 | 42.426 |

The additional field branch used its shared continuous training prior, with the robot-type identifier removed from every field input. It fires only if installation and joint parameters and compliance are observed, its positive mechanical scale is supported, and mass and flange COM are observed for every support group and the individual query group. The missing-mass mechanical branch requires all public mechanical parameters and all mass fields missing. The gates are mutually exclusive.

1,594,170 query evaluations triggered the unknown field, 832,230 triggered the existing missing-load branch and 2,709,390 triggered neither. For field-eligible queries the total mean fell from 0.763723 to 0.727449 mm. Four-source same-axis success rose from 42.1045% to 44.4965%, and same-query twelve-condition success from 15.0399% to 17.3256%.

Against v6, the combined predictor preserved all three mechanical components and all source and total orientations exactly. The maximum four-source closure discrepancy was 1.85e-6 in the published units. The other 3,541,620 query evaluations reused exactly the historical source results. The historical total sum of squared residuals was checked on all six axes for every installation and budget.

results.json contains axis results, separate gate-on and gate-off metrics, per-profile results and paired model-cluster bootstrap estimates. lock.json and receipt.json record sealed inputs and completed per-installation outputs. predict_research.py runs the combined public-input estimator without changing the deployed v6 release.
