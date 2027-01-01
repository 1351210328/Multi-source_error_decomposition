#!/usr/bin/env python3
"""GER-v12 零断层零浪费因果数据集生成与 41 项 Gate 1 门禁启动入口。"""
from __future__ import annotations

from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.dataset.generator import build_arg_parser_v12, run_generation_cli_v12  # noqa: E402


def main() -> None:
    parser = build_arg_parser_v12()
    run_generation_cli_v12(parser.parse_args())


if __name__ == "__main__":
    main()
