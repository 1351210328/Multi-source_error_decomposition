"""V12 虚拟集三维分层与 8/9 真机黑盒评估引擎导出包。"""
from src.eval.eval_real_v12 import (
    EXCLUDED_TINY_ROBOT_SEQS_V12,
    REAL_BUDGETS_V12,
    Real3DAdapterV12,
    RealPrediction3DV12,
    SEQUENCE_TO_PHYSICAL_ROBOT_V12,
    load_all_real_robots_v12,
    run_real_exp1_total_and_budgets_v12,
    run_real_exp2_single_source_v12,
)
from src.eval.eval_sim_v12 import (
    evaluate_sim_dual_view_suite_v12,
    evaluate_sim_split_cpu_v12,
    evaluate_sim_split_gpu_fp64_v12,
)

__all__ = [
    "EXCLUDED_TINY_ROBOT_SEQS_V12",
    "REAL_BUDGETS_V12",
    "Real3DAdapterV12",
    "RealPrediction3DV12",
    "SEQUENCE_TO_PHYSICAL_ROBOT_V12",
    "evaluate_sim_dual_view_suite_v12",
    "evaluate_sim_split_cpu_v12",
    "evaluate_sim_split_gpu_fp64_v12",
    "load_all_real_robots_v12",
    "run_real_exp1_total_and_budgets_v12",
    "run_real_exp2_single_source_v12",
]
