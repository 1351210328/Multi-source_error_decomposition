#!/usr/bin/env python3
"""V12 静态 FP64 无压缩张量缓存离线预编译 CLI 脚本。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import DEFAULT_MANIFEST_V12_PATH  # noqa: E402
from src.dataset.tensor_cache_v12 import compile_v12_tensor_cache  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="预编译 GER-v12 Train/Validation 无压缩 FP64 静态物理缓存")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V12_PATH)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--roles", type=str, nargs="+", default=["Train", "Validation"])
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    meta = compile_v12_tensor_cache(
        args.dataset_dir,
        args.report_dir,
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        roles=tuple(args.roles),
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
