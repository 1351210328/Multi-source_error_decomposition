#!/usr/bin/env python3
"""V10 虚拟数据集与真实机械臂统一黑盒评测命令行入口。

支持通过 `--predictor-factory module.path:factory_fn` 挂载任意遵循
`UnifiedRequestV10 -> PredictionV10` 接口的模型或基线，执行：
  - `sim-val`：Validation 集固定 b=512 选模综合评分；
  - `sim-test`：Test-ID / Test-OOD 全 7 档预算（8..512）10 项核心指标评测；
  - `real`：9 台真机（12 序列）实验一（总误差 + 多预算）与实验二（受控单源物理差分 6 指标）。
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import write_json_atomic  # noqa: E402
from src.dataset.loader import (  # noqa: E402
    ProductionV10,
    ReadOnlyTestDatasetV10,
    SIM_BUDGETS_V10,
    VALID_VIEWS_V10,
)
from src.eval.eval_real_v10 import (  # noqa: E402
    REAL_BUDGETS_V10,
    load_all_real_robots_v10,
    run_real_exp1_total_and_budgets_v10,
    run_real_exp2_single_source_diff_v10,
)
from src.eval.eval_sim_v10 import (  # noqa: E402
    evaluate_sim_split_v10,
    evaluate_sim_test_suite_v10,
    evaluate_validation_selection_v10,
)


def _resolve_factory(spec: str):
    if ":" not in spec:
        raise ValueError(f"predictor-factory 格式须为 'module.path:callable_name'，实际为 {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 虚拟集与真机黑盒评测命令行工具")
    parser.add_argument("--mode", choices=("sim-val", "sim-test", "real"), required=True, help="评测模式")
    parser.add_argument("--predictor-factory", required=True, help="无参预测器工厂路径，如 'my_mod:make_predictor'")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="GER-v10 虚拟数据集目录（sim 模式必填）")
    parser.add_argument("--report-dir", type=Path, default=None, help="GER-v10 审计报告目录（含 generation_fingerprint_manifest.json 与 audit/，sim 模式必填）")
    parser.add_argument("--manifest", type=Path, default=CODE_ROOT / "configs" / "split_manifest.v10.json", help="冻结机型划分清单路径")
    parser.add_argument("--real-data-root", type=Path, default=None, help="真机数据根目录（real 模式必填）")
    parser.add_argument("--split", choices=("Test-ID", "Test-OOD"), default="Test-ID", help="sim-test 划分角色")
    parser.add_argument("--views", nargs="+", default=list(VALID_VIEWS_V10), help="虚拟评测观测视图")
    parser.add_argument("--workers", type=int, default=8, help="虚拟集并行进程数")
    parser.add_argument("--diff-budget", type=int, default=256, help="真机实验二受控差分支持集预算")
    parser.add_argument("--output-json", type=Path, required=True, help="评测结果 JSON 输出路径")
    args = parser.parse_args()

    factory = _resolve_factory(args.predictor_factory)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "sim-val":
        if args.dataset_dir is None or args.report_dir is None:
            raise ValueError("sim-val 模式必须同时提供 --dataset-dir 与 --report-dir")
        ds = ProductionV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
        recs = ds.records("Validation")
        result = evaluate_validation_selection_v10(
            factory,
            lambda: ProductionV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir),
            recs,
            views=tuple(args.views),
            workers=args.workers,
        )
    elif args.mode == "sim-test":
        if args.dataset_dir is None or args.report_dir is None:
            raise ValueError("sim-test 模式必须同时提供 --dataset-dir 与 --report-dir")
        ds = ReadOnlyTestDatasetV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir)
        recs = ds.records(args.split)
        suite = evaluate_sim_test_suite_v10(
            factory,
            lambda: ReadOnlyTestDatasetV10(args.dataset_dir, manifest_path=args.manifest, report_dir=args.report_dir),
            recs,
            budgets=SIM_BUDGETS_V10,
            workers=args.workers,
        )
        result = {"split": args.split, **suite}
    else:
        if args.real_data_root is None:
            raise ValueError("real 模式必须提供 --real-data-root")
        predictor = factory()
        datasets = load_all_real_robots_v10(args.real_data_root)
        result = {
            "exp1_total_and_budgets": run_real_exp1_total_and_budgets_v10(
                predictor, datasets, budgets=REAL_BUDGETS_V10
            ),
            "exp2_single_source_diff": run_real_exp2_single_source_diff_v10(
                predictor, datasets, budget=args.diff_budget
            ),
        }

    write_json_atomic(args.output_json, result)
    print(f"[V10 Eval Complete] 结果已写入 {args.output_json}")
    if args.mode == "sim-val":
        print(f"  Validation selection_score (b=512): {result['selection_score']:.4f}")
    elif args.mode == "real":
        print("  Exp2 6-metric summary:", json.dumps(result["exp2_single_source_diff"]["summary_6_metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
