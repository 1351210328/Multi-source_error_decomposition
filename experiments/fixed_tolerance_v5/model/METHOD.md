# Support-conditioned world-frame decomposition with a fixed error tolerance

The input is a fixed installation, its public nominal geometry, an unordered set of measured support records and commanded queries. Unavailable optional physical fields carry explicit missing-value masks. No simulated installation identity, oracle source values or measured query values enter prediction. Training and development labels are the four simulator-defined conditional mean vectors in world coordinates. The six coordinates encode millimetres of position and degrees of orientation-error rotation vector.

## Conditioning a new installation

For each observed support command, compute the original frozen model's installation, joint and payload components. Subtract their sum from measured support position residuals. If measured orientation is available, form its relative rotation vector and subtract the three corresponding known-mechanism predictions. For the posterior only, express small angular displacement as equivalent millimetres at the nominal reach. Geometry scales use public nominal robot information.

The design matrix H contains six rigid-installation and six joint columns. With p the target TCP position relative to the nominal robot origin, l the nominal reach, a_j the nominal axis and o_j the point on that axis, the position maps are [I, -skew(p/l)] and [a_j cross ((p-o_j)/l)]. The orientation maps in reach-equivalent units are [0, I] and the six nominal axis vectors. Public masks attenuate already observed physical quantities.

A positive definite support covariance K is the sum of pose similarity, load-token similarity, a shared covariance and a positive diagonal nugget. Pose similarity is an RBF in reach-normalized target position and quaternion chordal discrepancy 1 - (q dot q') squared. With a diagonal regularizer P, solve the strictly convex generalized least squares problem

    minimise ||L^-1 (y_p - H_p beta)||_F^2
           + 1.6^2 ||y_rot_observed - H_rot_observed beta||_2^2
           + beta^T P beta,   L L^T = K.

The corresponding smooth field estimate on each query is k(query,support) K^-1 (y_p-H_p beta). H(q) beta supplies installation and joint adjustment vectors. These are support-conditioned hypotheses, not uniquely identified physical parameters. The angular unknown field prior is zero in this particular feature; the conserved correction still has an angular output.

## Allocation and objective

A small shared MLP receives public mask availability, load and coverage, robot reach, budget, support residual RMS and baseline source magnitudes. It predicts source-specific scalar coefficients separately for a position or orientation 3-vector. Its vector bank combines the posterior smooth-field discrepancy, geometric adjustment, original residual and known-source directions, the v4 adjustment and observed load contrasts. Known zero mass forbids a payload transfer. The first three corrections are d1, d2, d3, and the fourth is -(d1+d2+d3). The original total head and completion head are frozen. The deployed predictor retains geometric sums and the exact original total.

At a query and axis, the four component predictions have errors e_s. Domain tolerance t is constant across all query axes of the same physical unit. Hard success is max_s |e_s| <= t. Training uses a differentiable soft maximum over sources and sigmoid miss loss, plus a log-squared source error term that also supplies a gradient outside the threshold and a small correction penalty. Source labels appear only in this outer training loss and evaluation.

The globally locked thresholds come from incumbent total predictions on all 433 development installations, 865,685 distinct physical rows and six equal support budgets. They are 0.1580035493562464 mm and 0.0035938768489664867 degrees. The component criterion applies each threshold to one coordinate. An all-three-coordinate position success is additionally reported and is a more stringent event than an individual-axis success.

## Reproduction

Use the genshin environment through scripts/network_python. extract.py creates reproducible fit caches from 3013 training installations, one budget per installation. Every train row participates in every epoch. Development uses every one of its rows at each of six budgets. fit.py trains and selects the registered two-domain candidates. position_only.py independently trains a supplementary position-only candidate whose angular correction stays zero. The primary and supplementary rules are in prespecification.json and position_only_protocol.json. verify.py checks the public prediction wrapper. The frozen world dataset and exactly hashed predecessor remain separately available in experiments/world_sources_v4.

For ordinary inference pass model/best.pt and its adjacent code directory to inference.predict.FrozenScenePredictor. To load a research checkpoint inside model/candidates, explicitly pass model/code as the model_dir. Source adjustments contain evidence from the measured support set; results on simulator-defined sources do not establish the corresponding physical-source errors on real machines.
