# Conditional source decisions for a fixed coordinate-wise positioning tolerance

The deployment objective counts each of four position-source coordinates separately. A correct installation X coordinate earns a success even if the payload or unknown source on that same record is outside the interval. Each target coordinate has an absolute tolerance of 0.158004 mm. This experiment conditions on observed support measurements, keeps the v6 total fixed, and estimates an additive position decomposition.

## Decision principle

Let b_s be the incumbent source on one query axis and E_s = true_s - b_s its unknown correction. A predicted correction d_s earns a hit when |E_s - d_s| <= tau. The expected number of hits given the public information x is

    U(d | x) = sum_s [ F_s(d_s + tau | x) - F_s(d_s - tau | x) ].

For continuous residual distributions this expression follows directly from linearity of expectation. The sources may remain statistically dependent. The feasible set requires sum_s d_s = 0 and d_s = 0 for known physical contributions. It contains the incumbent all-zero correction. An estimated utility or finite action dictionary only approximates the true conditional optimum, so gains are determined from holdout measurements.

One network parameterizes four source-coordinate laws with five-component logistic mixtures. The centers include no correction, a zero physical contribution, a support-conditioned physical proposal, and two learned displacements. A supervised loss combines the log density of simulated source errors, proper binary interval-hit scores at proposed centers, and a coverage term for learned modes. At deployment the model considers constrained allocations assigning the compensating remainder to an eligible source, individual transfers, and balanced projections. It selects a feasible action maximizing the sum of the four interval probabilities.

A second network directly learns the expected change in the number of correct source coordinates under pair transfers. For a pair (i,j), a proposal adds delta to component i and subtracts it from j. The supervised target is the difference of the two post-action and the two pre-action hit indicators. Ten candidate shifts per pair use the incumbent contributions and support-derived physical proposals. Two disjoint pairs have additive change in the expected hit count because no source is touched twice. For four sources the three disjoint-pair matchings can all be evaluated. Each pair may choose no transfer. This design trains on the exact threshold decisions observed during simulation.

## Information and physical restrictions

Each query has 169 public scalar descriptors derived from its command, target position/orientation, nominal kinematics and scale, public values with explicit availability masks, original source predictions, and statistics of the support set. Support statistics include observed total position, residuals after the frozen known mechanisms, and angular measurements when available. Shared supports enter global, load-token-conditioned, pose-proximity and joint-command-proximity averages. Both descriptions are invariant to the ordering of support records; no query measurement or hidden physical label is supplied. Simulator source labels form the outer supervised targets only.

If an installation translation coordinate and installation rotation are both observed, that installation contribution coordinate is protected. All joint-offset coordinates observed protects the joint source. Known zero mass protects the payload source. Known mass, load COM and joint compliance also protect the payload source. Other known scalar inputs stay supplied to the frozen equations. The correction of a fourth source is always computed as the negative sum of the three applied known-source corrections. The six-coordinate total, source rotations and parameter completion are returned exactly from v6. The coordinate-wise policy is defined in the fixed workcell axes used by the evaluation.

## Training and validation

Training uses 3,013 original training installations, covering all 6,024,995 rows once per epoch with the preassigned support budget for each installation. Both pose-disjoint complementary folds contribute. Each of 433 development installations is evaluated at all six support budgets, for 5,194,110 query–budget evaluations. This is a development-based model choice. No calibration or test query labels are opened by the training and choice programs.

Two mixture fits and two direct pair regressors each train for 16 epochs. The registered candidate family includes the epoch 3, 8 and 16 snapshots at three confidence margins. Model selection is by the overall source-coordinate hit proportion. Individual source accuracy, all-twelve success, per-budget and profile results, and source vector RMS values are independently reported to make accuracy trade-offs visible. The sweeps use float32 cached relative labels. exact_dev.py recomputes the selected and incumbent counts against original float64 simulation source labels in the identical query order. verify_public.py exercises standard public inference and repeatable support caching.

The release has a standalone checkpoint and adjacent code folder under release/. A pre-existing deployed model is not overwritten. The simulation source labels provide accuracy evidence only for the defined generator mechanisms.
