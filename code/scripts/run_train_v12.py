#!/usr/bin/env python3
"""V12 统一 GPU 并行训练入口（支持 Main / B1–B9 / I1–I3 / D1 / S5–S8 与 721 倍数随机种子）。"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import DEFAULT_MANIFEST_V12_PATH  # noqa: E402
from src.models.ec_nreml_v12 import CHAMPION_EC_NREML_V12_TRAIN_CONFIG  # noqa: E402
from src.models.registry import build_v12_ablation_kwargs  # noqa: E402
from src.models.trainer_v12 import train_v12_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 双微批视图均衡 GPU 并行训练引擎")
    parser.add_argument("--route", type=str, default="ec_nreml_v12",
                        help="模型路线：ec_nreml_v12 | phys_tnp_d | anp_multihead | phys_dkt | phys_deeponet")
    parser.add_argument("--variant", type=str, default="main",
                        help="当 route=ec_nreml_v12 时的变体名：main | B1_no_quotient..B9_no_reml_cal | I1..I3 | D1_ideal_dist_only")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V12_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=721, help="显式采用 721 / 721*2 (1442) / 721*3 (2163)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--episodes-per-epoch", type=int, default=CHAMPION_EC_NREML_V12_TRAIN_CONFIG["episodes_per_epoch"])
    parser.add_argument("--micro-batch-per-view", type=int, default=CHAMPION_EC_NREML_V12_TRAIN_CONFIG["micro_batch_per_view"])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=CHAMPION_EC_NREML_V12_TRAIN_CONFIG["weight_decay"])
    parser.add_argument("--grad-clip", type=float, default=CHAMPION_EC_NREML_V12_TRAIN_CONFIG["grad_clip"])
    parser.add_argument("--val-per-model-epoch", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=6)
    parser.add_argument("--top-k-full-val", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-full-val-final", action="store_true")
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    args = parser.parse_args()

    route = args.route.lower().strip()
    if route == "ec_nreml_v12":
        model_kwargs, ideal_only = build_v12_ablation_kwargs(args.variant)
        default_epochs = CHAMPION_EC_NREML_V12_TRAIN_CONFIG["epochs"]
        default_lr = CHAMPION_EC_NREML_V12_TRAIN_CONFIG["lr"]
    else:
        # S5–S8 官方推荐学习率与 12 轮训练配置
        model_kwargs, ideal_only = {}, False
        default_epochs = 12
        default_lr = 5e-4 if route in ("phys_tnp_d", "anp_multihead") else 1e-3

    train_v12_model(
        route=route,
        dataset_dir=args.dataset_dir,
        report_dir=args.report_dir,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        manifest_path=args.manifest,
        model_kwargs=model_kwargs,
        ideal_dist_only=ideal_only,
        epochs=int(args.epochs if args.epochs is not None else default_epochs),
        episodes_per_epoch=int(args.episodes_per_epoch),
        micro_batch_per_view=int(args.micro_batch_per_view),
        lr=float(args.lr if args.lr is not None else default_lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        val_per_model_epoch=int(args.val_per_model_epoch),
        val_batch_size=int(args.val_batch_size),
        full_val_final=(not args.no_full_val_final),
        top_k_full_val=int(args.top_k_full_val),
        workers=int(args.workers),
        seed=int(args.seed),
        device_str=str(args.device),
        resume_ckpt=args.resume_ckpt,
    )


if __name__ == "__main__":
    main()
