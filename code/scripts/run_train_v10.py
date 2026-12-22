#!/usr/bin/env python3
"""V10 五条平行候选深度神经网络训练与 Validation 选模命令行入口（绝不触碰 Test 集）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.models.registry import ALL_ROUTES_V10  # noqa: E402
from src.models.trainer_v10 import train_v10_route  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="V10 平行候选模型元训练与 Validation 选模工具")
    parser.add_argument("--route", choices=ALL_ROUTES_V10, required=True, help="候选模型路线名称")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="GER-v10 虚拟数据集根目录")
    parser.add_argument("--report-dir", type=Path, required=True, help="GER-v10 审计报告目录")
    parser.add_argument("--out-dir", type=Path, required=True, help="实验输出目录（须位于 /mnt/sdc/.../experiments/）")
    parser.add_argument("--manifest", type=Path, default=CODE_ROOT / "configs" / "split_manifest.v10.json")
    parser.add_argument("--model-kwargs", type=str, default="{}", help="JSON 格式模型构造参数（用于消融与迭代）")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--episodes-per-epoch", type=int, default=3710)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.06, help="学习率预热比例（按路线可定制）")
    parser.add_argument("--min-lr-ratio", type=float, default=0.05, help="余弦退火终值学习率比例")
    parser.add_argument("--jac-reg-weight", type=float, default=1e-3)
    parser.add_argument("--m-cfg-sub", type=int, default=48)
    parser.add_argument("--val-per-model-epoch", type=int, default=8, help="每轮快速监控时每款 ID 机型抽取的 Validation 台数（0=全量 2120）")
    parser.add_argument("--no-full-val-final", action="store_true", help="跳过终轮全量 2,120 台 Validation 评估")
    parser.add_argument("--top-k-full-val", type=int, default=3, help="终盘在全量 2,120 台 Validation 上无偏复核的 Top-K 候选轮次（另自动含末轮）")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    args = parser.parse_args()

    model_kwargs = json.loads(args.model_kwargs)
    train_v10_route(
        route=args.route,
        dataset_dir=args.dataset_dir,
        report_dir=args.report_dir,
        out_dir=args.out_dir,
        manifest_path=args.manifest,
        model_kwargs=model_kwargs,
        epochs=args.epochs,
        episodes_per_epoch=args.episodes_per_epoch,
        accum_steps=args.accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_ratio=args.warmup_ratio,
        min_lr_ratio=args.min_lr_ratio,
        jac_reg_weight=args.jac_reg_weight,
        m_cfg_sub=args.m_cfg_sub,
        val_per_model_epoch=args.val_per_model_epoch,
        full_val_final=(not args.no_full_val_final),
        top_k_full_val=args.top_k_full_val,
        workers=args.workers,
        seed=args.seed,
        device_str=args.device,
        resume_ckpt=args.resume_ckpt,
    )


if __name__ == "__main__":
    main()
