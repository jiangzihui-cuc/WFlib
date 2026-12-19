"""Train a WFlib-Pro model.

    python exp/train.py --dataset synthetic --model DFPro --epochs 8
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wflib_pro import data, engine  # noqa: E402
from wflib_pro.models import MODEL_DEFAULTS, build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="WFlib-Pro training")
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True, choices=sorted(MODEL_DEFAULTS))
    p.add_argument("--feature", default=None, help="default: per-model (DIR or TAF)")
    p.add_argument("--seq_len", type=int, default=None)
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--out_dir", default="./runs")
    p.add_argument("--save_name", default="pro")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "none"])
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--aux_weight", type=float, default=0.5,
                   help="weight of SupCon on the embedding (HolmesPro)")
    p.add_argument("--trunc_prob", type=float, default=0.5,
                   help="probability of truncating a training trace (0 disables)")
    p.add_argument("--trunc_low", type=float, default=0.2)
    p.add_argument("--trunc_high", type=float, default=1.0)
    p.add_argument("--amp", action="store_true", help="bf16 autocast")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay, 0 disables")
    p.add_argument("--early_stop", type=int, default=10)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--metric", default="accuracy", choices=["accuracy", "f1_macro"])
    p.add_argument("--pretrained", default=None)
    args = p.parse_args()

    defaults = MODEL_DEFAULTS[args.model]
    feature = args.feature or defaults["feature"]
    seq_len = args.seq_len or defaults["seq_len"]

    engine.set_seed(args.seed)
    train_ds = data.build_dataset(
        args.data_root, args.dataset, "train", feature, seq_len,
        train=True, trunc_prob=args.trunc_prob, trunc_low=args.trunc_low,
        trunc_high=args.trunc_high, seed=args.seed,
    )
    valid_ds = data.build_dataset(args.data_root, args.dataset, "valid", feature, seq_len, train=False)

    y = np.asarray(train_ds.y).astype(int)
    num_classes = int(y.max()) + 1
    assert len(np.unique(y)) == num_classes, "labels must be contiguous 0..C-1"
    print(f"train={len(train_ds)} valid={len(valid_ds)} classes={num_classes} "
          f"feature={feature} seq_len={seq_len}")
    print(f"epochs={args.epochs} batch_size={args.batch_size} lr={args.lr} "
          f"optimizer={args.optimizer} trunc_prob={args.trunc_prob} "
          f"ema={args.ema} aux_weight={args.aux_weight}")

    train_loader = data.build_loader(train_ds, args.batch_size, True, args.workers)
    valid_loader = data.build_loader(valid_ds, max(args.batch_size, 128), False, args.workers)

    model = build_model(args.model, num_classes, aux_weight=args.aux_weight) if args.model == "HolmesPro" \
        else build_model(args.model, num_classes)
    if args.pretrained:
        ckpt = torch_load(args.pretrained)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)
        print("loaded pretrained weights")

    cfg = engine.TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, optimizer=args.optimizer, scheduler=args.scheduler,
        warmup_ratio=args.warmup_ratio, clip=args.clip, label_smoothing=args.label_smoothing,
        aux_weight=args.aux_weight, trunc_prob=args.trunc_prob, amp=args.amp, ema=args.ema,
        early_stop=args.early_stop, grad_accum=args.grad_accum, workers=args.workers,
        device=args.device, seed=args.seed, metric=args.metric,
    )
    meta = {
        "model": args.model, "num_classes": num_classes, "feature": feature,
        "seq_len": seq_len, "dataset": args.dataset, "task": model.task,
        "needs_mask": model.needs_mask, "classes": int(num_classes),
    }
    out_path = os.path.join(args.out_dir, args.dataset, args.model, f"{args.save_name}.pt")
    engine.fit(model, train_loader, valid_loader, cfg, num_classes, meta, out_path)


def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu")


if __name__ == "__main__":
    main()
