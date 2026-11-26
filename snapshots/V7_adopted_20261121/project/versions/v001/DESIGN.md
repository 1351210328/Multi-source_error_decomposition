# Fixed-weight, support-conditioned inference of source contributions

Version 001. The state is inferred per installation and reused for every query. The encoder and its hyperparameters are trained across installations. The physical world generators, training episodes and held-out sites are recorded by the data and training pipelines.

## Conditional field and coordinate conventions

Let L be the robot's nominal reach in mm. Internally a pose error is [dp, L dw], where dp is measured in mm and dw is the logarithm of R_actual R_command^T in radians in the same reference frame. Blockwise output converts L dw to degrees. The log is taken around each commanded frame. A coordinate rotation rotates both vector blocks. Neural coordinate features do not imply exact global rotation equivariance.

In the target pose, nominal forward kinematics gives revolute axis u_j and origin o_j. Write p for the nominal tool position, t_B for the mounting pivot and [v]_x w for v cross w. A first-order perturbation around the commanded state gives

    dp = dt + dw_B cross (p-t_B) + sum_j (u_j cross (p-o_j)) dtheta_j
    dw = dw_B + sum_j u_j dtheta_j
    dtheta = delta + diag(tau) c
    tau_j = u_j dot ((p + R com - o_j) cross (m g))

Units are converted explicitly in geometry.py and model.py. In an actual base coordinate frame the two direct installation blocks vanish. This linearization realizes a six-vector prediction for installation, fixed joint and payload contributions, each dependent on the query. The ordered columns A encode those three blocks. The known nonlinear generative labels use average marginal effects. Along smooth perturbations of size epsilon, the attribution of one mechanism equals its linear term plus O(epsilon squared): expand the forward map at every switch combination, subtract two expansions and average over six orders. Cross terms enter at second order. The first-order physical model therefore has a stated approximation error and a virtual component-label test.

## Partial information as boundary conditions

For every episode there is an observation indicator M and a separately supervised target indicator. Numerical zero is a possible observed value. A symmetric set encoder computes h = mean_i psi(x_i,y_i,M_i). A second symmetric mean over records sharing an anonymous load token supplies h_g. The prior mean and dispersion of physical coefficients depend on h and the visible static parameters. The load head combines h and h_g, known values and availability indicators. Disclosed coordinates of a physical parameter are clamped to their observed values and have zero conditional variance. Quaternion rotations are clamped as legal blocks. The same inferred scene coordinates and group masses are used at every support and query point. Dependence on y inside the encoder makes this an amortized, data-conditioned estimator. No calibrated posterior probability interpretation is asserted for these dispersions.

## Source estimation with an observed-output kernel solve

Conditional on the neural encoder, approximate the field by A theta + f with prior center A theta0 + mu(x), parameter scale D, and residual kernel K. Only measured scalar components enter the stack via an observation selector H. Conditional residual mean is expressed in a reproducing kernel Hilbert space. The episode optimization in whitened coordinates is

    minimize ||R^(-1/2) (y-H(A theta0 + A D v + mu + f))||^2 + ||v||^2 + ||f||_K^2.

R is diagonal and strictly positive. Substitution of the stationarity conditions gives G=HAD, S=G G^T + H K H^T + R, b=S^(-1)(y-H(A theta0+mu)), v=G^T b and f(x)=K(x,S) H^T b. The learned Gaussian kernel uses distances in joint, target position, attitude, load and neural feature coordinates. Gram positivity follows from the Gaussian kernel composed with a feature map. Multiplication by a positive scalar per output preserves positivity. Positive R makes S invertible even with duplicate supports. The implemented solve uses double precision on the factorization. Nonnegative compliance is projected after solving. The unconstrained stationarity calculation describes the preprojection, and the physical sum is computed using the projected value.

A permutation of support records conjugates S and permutes the right hand side, preserving both posterior corrections. Shared parameters are identical across queries by construction. Holding D_j=0 fixes observed coordinates. Summing the four output vectors gives the returned total. These statements specify structural invariants independently of trained accuracy.

## Distinguishability and training

If a perturbation v of the missing physical coordinates satisfies HAv=0, yet A_k(query)v differs from zero, support totals alone cannot guarantee that source. With a flexible residual there is also ambiguity between parameter change and an opposite residual. Regularization selects one solution and cannot prove universal physical recovery. Source supervision, changed support coverage, parameter recovery, missingness tests and alternative generator mechanisms measure the empirical limits. A hidden load group seen only in the query has no group measurements; its reported completion status is unresolved and the network uses a prior expectation for prediction. Other imputed statuses indicate model-derived values, not certified identifiability.

Training should score conditional means, orientation, individual source vectors, missing coordinates with truth, and the total position prediction used on real measurements. Position-only real data enables evaluation of totals. Real source and attitude scores require separate reference measurements. The contribution and imputation losses couple evidence across sites. Compare pure total-only conditioning, physical fitting, empirical kernel ridge, residual-only and virtual pretraining under equivalent budgets. Covariance and interval calibration are later tasks.

Deep Sets provides the support permutation principle. Conditional neural processes motivate context-conditioned prediction. The representer theorem and linear inverse problems supply the masked physical and kernel solve. The proposed coupling is a research hypothesis about partially measured multi-robot installations and its success depends on held-out evaluations. It provides neither a proof of empirical superiority nor a literature priority claim.

