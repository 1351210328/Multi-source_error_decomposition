"""V12 数据集协议、41 项门禁生成器与角色隔离读取器导出包。"""
from __future__ import annotations

from .generator import (
    RuntimeV12,
    build_arg_parser_v12,
    build_audit_report_v12,
    evaluate_gate1_v12,
    generate_installation_v12,
    run_generation_cli_v12,
)
from .loader import (
    EpisodeV12,
    GridV12,
    POS3D_VIEW_V12,
    POSE6D_VIEW_V12,
    ProductionV12,
    ReadOnlyTestDatasetV12,
    RecordV12,
    SIM_BUDGETS_V12,
    SIM_TEST_PRIMARY_BUDGET_V12,
    UnifiedRequestV12,
    VALID_VIEWS_V12,
    VAL_SELECTION_BUDGET_V12,
    normalize_view_v12,
)
from .protocol import (
    DEFAULT_V12_PROTOCOL_PATH,
    RobotProfileV12,
    SAMPLING_REGIMES_V12,
    TIER_ORDER_V12,
    TierSpecV12,
    load_v12_protocol,
    payload_com_schedule_v12,
    validate_v12_protocol,
)
from .tensor_cache_v12 import (
    BalancedDualViewStepDatasetV12,
    CachedValidationDatasetV12,
    TRAIN_BUDGET_PROBS_V12,
    build_physics_ops_from_cache_v12,
    compile_v12_tensor_cache,
)

__all__ = [
    "DEFAULT_V12_PROTOCOL_PATH",
    "EpisodeV12",
    "GridV12",
    "POS3D_VIEW_V12",
    "POSE6D_VIEW_V12",
    "ProductionV12",
    "ReadOnlyTestDatasetV12",
    "RecordV12",
    "RobotProfileV12",
    "RuntimeV12",
    "SAMPLING_REGIMES_V12",
    "SIM_BUDGETS_V12",
    "SIM_TEST_PRIMARY_BUDGET_V12",
    "TIER_ORDER_V12",
    "TierSpecV12",
    "UnifiedRequestV12",
    "VALID_VIEWS_V12",
    "VAL_SELECTION_BUDGET_V12",
    "build_arg_parser_v12",
    "build_audit_report_v12",
    "evaluate_gate1_v12",
    "generate_installation_v12",
    "load_v12_protocol",
    "normalize_view_v12",
    "payload_com_schedule_v12",
    "run_generation_cli_v12",
    "validate_v12_protocol",
]
