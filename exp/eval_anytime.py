"""Anytime inference: accuracy vs. observed fraction, plus a confidence-based
early-exit policy.

    python exp/eval_anytime.py --checkpoint runs/synthetic_open/HolmesPro/pro.pt --scenario open
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wflib_pro import data, engine, metrics  # noqa: E402
from wflib_pro.models import build_model  # noqa: E402
from wflib_pro.models.holmes import compute_centroids  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--split", default="test")
    p.add_argument("--scenario", default="closed", choices=["closed", "open"])
    p.add_argument("--ps", type=int, nargs="+", default=list(range(20, 101, 10)))
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    ckpt = engine.load_checkpoint(args.checkpoint)
    meta = ckpt["meta"]
    num_classes = int(meta["num_classes"])
    feature, seq_len = meta["feature"], int(meta["seq_len"])
    dataset = args.dataset or meta["dataset"]
    model = build_model(meta["model"], num_classes)
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()

    centroids = None
    if model.task == "embed":
        train_ds = data.build_dataset(args.data_root, dataset, "train", feature, seq_len, train=False)
        train_loader = data.build_loader(train_ds, args.batch_size, False, args.workers)
        emb, labels = engine.embed_loader(model, train_loader, args.device)
        centroids = compute_centroids(emb, labels, num_classes)

    probs_by_p, y_ref = [], None
    print(f"{'p(%)':>5s} {'acc':>7s} {'f1':>7s}")
    for frac in args.ps:
        ds = data.build_dataset(args.data_root, dataset, args.split, feature, seq_len,
                                train=False, force_trunc=frac / 100.0)
        loader = data.build_loader(ds, args.batch_size, False, args.workers)
        res = engine.predict(model, loader, args.device, num_classes, centroids)
        if y_ref is None:
            y_ref = res["y_true"]
        m = metrics.classification_metrics(res["y_true"], res["y_pred"], num_classes)
        probs_by_p.append(res["probs"])
        print(f"{frac:5d} {m['accuracy']:7.4f} {m['f1_macro']:7.4f}", flush=True)

    policy = metrics.anytime_policy(probs_by_p, y_ref, list(args.ps), threshold=args.threshold)
    print(f"\nanytime policy (tau={args.threshold}): accuracy={policy['accuracy']:.4f} "
          f"mean_observed={policy['mean_observed_ratio']*100:.1f}% "
          f"early_exit={policy['early_exit_rate']*100:.1f}%")
    print("=" * 64)
    print(f"ANYTIME RESULT  accuracy={policy['accuracy']:.4f}  "
          f"mean_observed={policy['mean_observed_ratio']*100:.1f}%  "
          f"early_exit={policy['early_exit_rate']*100:.1f}%")
    print("=" * 64)

    out = args.out or os.path.splitext(args.checkpoint)[0] + "_anytime.json"
    with open(out, "w") as fp:
        json.dump({"ps": args.ps, "per_p_accuracy": policy["per_p_accuracy"],
                   "policy": policy}, fp, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
