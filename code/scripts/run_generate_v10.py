#!/usr/bin/env python3
"""GER-v10 虚拟数据集先导/全量生产生成命令行入口。

服务器端运行示例（必须先激活 genshin 环境，并将输出目录指向 /mnt/sdc/ubuntu/zbw/...）：
    python code/scripts/run_generate_v10.py \
        --output /mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/ger_v10_pilot \
        --report-dir /mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/reports/ger_v10_pilot \
        --slots 8 --workers 16 --require-gate-pass
"""
from __future__ import annotations

from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.dataset.generator import build_arg_parser_v10, run_generation_cli_v10  # noqa: E402


def main() -> None:
    parser = build_arg_parser_v10()
    args = parser.parse_args()
    run_generation_cli_v10(args)


if __name__ == "__main__":
    main()
