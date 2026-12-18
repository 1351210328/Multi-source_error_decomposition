"""V10 模型输入输出契约、零学习参数解析物理引擎、无量纲关系诊断量与架构约束验收模块。"""
from V10.src.io.contracts import (
    FULL_VIEW_V10,
    MISSING_OBS_VIEW_V10,
    ValidatedRequestV10,
    validate_prediction_v10,
    validate_request_v10,
)
from V10.src.io.diagnostics import (
    EDiagnosticsV10,
    GRDiagnosticsV10,
    NeuralDiagnosticsV10,
    ScaleAnchorV10,
    extract_neural_diagnostics_v10,
)
from V10.src.io.physics_engine import (
    EXTRINSIC_G_INDICES,
    GEOMETRY_DIM,
    INTRINSIC_G_INDICES,
    METRIC_WEIGHTS_6D,
    PhysicsOperatorsV10,
    build_physics_operators_v10,
    pos_obs_jacobian_np,
)
from V10.src.io.verification import (
    BLACKLIST_NEURAL_INPUT_NAMES,
    run_io_contract_verification_suite_v10,
    scale_request_error_v10,
    shift_request_geometry_v10,
    verify_blacklist_isolation,
    verify_causal_load_invariance,
    verify_geometric_shift_equivariance,
    verify_scale_equivariance,
    verify_views_and_mandatory_rejection,
)

__all__ = [
    "BLACKLIST_NEURAL_INPUT_NAMES",
    "EDiagnosticsV10",
    "EXTRINSIC_G_INDICES",
    "FULL_VIEW_V10",
    "GEOMETRY_DIM",
    "GRDiagnosticsV10",
    "INTRINSIC_G_INDICES",
    "METRIC_WEIGHTS_6D",
    "MISSING_OBS_VIEW_V10",
    "NeuralDiagnosticsV10",
    "PhysicsOperatorsV10",
    "ScaleAnchorV10",
    "ValidatedRequestV10",
    "build_physics_operators_v10",
    "extract_neural_diagnostics_v10",
    "pos_obs_jacobian_np",
    "run_io_contract_verification_suite_v10",
    "scale_request_error_v10",
    "shift_request_geometry_v10",
    "validate_prediction_v10",
    "validate_request_v10",
    "verify_blacklist_isolation",
    "verify_causal_load_invariance",
    "verify_geometric_shift_equivariance",
    "verify_scale_equivariance",
    "verify_views_and_mandatory_rejection",
]
