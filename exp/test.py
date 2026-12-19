"""Evaluate a trained WFlib-Pro checkpoint (closed / open world, TTA, calibration).

    python exp/test.py --checkpoint runs/synthetic/DFPro/pro.pt --scenario closed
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
    p = argparse.ArgumentParser(description="WFlib-Pro evaluation")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", default=None, help="default: from checkpoint meta")
    p.add_argument("--data_root", default="./datasets")
    p.add_argument("--split", default="test", choices=["valid", "test"])
    p.add_argument("--scenario", default="closed", choices=["closed", "open"])
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tta", type=int, default=0, help="number of +/- shifts to average")
    p.add_argument("--calibrate", action="store_true", help="temperature scaling + open threshold")
    p.add_argument("--fpr", type=float, default=0.01)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    ckpt = engine.load_checkpoint(args.checkpoint, map_location="cpu")
    meta = ckpt.get("meta", {})
    model_name = meta.get("model")
    if not model_name:
        raise SystemExit("checkpoint has no metadata; retrain with exp/train.py")
    num_classes = int(meta["num_classes"])
    feature, seq_len = meta["feature"], int(meta["seq_len"])
    dataset = args.dataset or meta.get("dataset")
    print(f"model={model_name} classes={num_classes} feature={feature} seq_len={seq_len} dataset={dataset}")

    model = build_model(model_name, num_classes)
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()

    ds_kwargs = dict(train=False)
    valid_ds = data.build_dataset(args.data_root, dataset, "valid", feature, seq_len, **ds_kwargs)
    test_ds = data.build_dataset(args.data_root, dataset, args.split, feature, seq_len, **ds_kwargs)
    valid_loader = data.build_loader(valid_ds, args.batch_size, False, args.workers)
    test_loader = data.build_loader(test_ds, args.batch_size, False, args.workers)

    centroids = None
    if model.task == "embed":
        train_ds = data.build_dataset(args.data_root, dataset, "train", feature, seq_len, **ds_kwargs)
        train_loader = data.build_loader(train_ds, args.batch_size, False, args.workers)
        emb, labels = engine.embed_loader(model, train_loader, args.device)
        centroids = compute_centroids(emb, labels, num_classes)

    # ---- calibration on the validation split -------------------------------
    temperature, open_threshold = 1.0, None
    if args.calibrate:
        val = engine.predict(model, valid_loader, args.device, num_classes, centroids, tta=args.tta)
        if val["logits"] is not None:
            temperature = metrics.fit_temperature(val["logits"], val["y_true"])
            val["probs"] = metrics.apply_temperature(val["logits"], temperature)
        if args.scenario == "open":
            open_label = num_classes - 1
            open_scores = val["score"][val["y_true"] == open_label]
            mon_scores = val["score"][val["y_true"] != open_label]
            open_threshold = metrics.choose_open_threshold(open_scores, mon_scores, args.fpr)

    # ---- test ---------------------------------------------------------------
    res = engine.predict(model, test_loader, args.device, num_classes, centroids, tta=args.tta)
    if res["logits"] is not None:
        probs_before = res["probs"]
        probs_after = metrics.apply_temperature(res["logits"], temperature)
        ece_before = metrics.expected_calibration_error(probs_before, res["y_true"])
        ece_after = metrics.expected_calibration_error(probs_after, res["y_true"])
        if args.calibrate:
            res["probs"] = probs_after
            res["y_pred"] = probs_after.argmax(axis=1)
    else:
        ece_before = ece_after = None

    report = metrics.classification_metrics(res["y_true"], res["y_pred"], num_classes)
    report["ece"] = ece_before
    if args.calibrate:
        report["ece_calibrated"] = ece_after
        report["temperature"] = temperature

    if args.scenario == "open":
        open_label = num_classes - 1
        thr = open_threshold if open_threshold is not None else float(np.quantile(res["score"], 0.01))
        pred_open = res["y_pred"].copy()
        pred_open[res["score"] < thr] = open_label
        report["open_threshold"] = float(thr)
        report["r_precision"] = metrics.r_precision(res["y_true"], pred_open, open_label)
        report["open_world_metrics"] = metrics.classification_metrics(res["y_true"], pred_open, num_classes)
        mon = res["score"][res["y_true"] != open_label]
        opn = res["score"][res["y_true"] == open_label]
        report["tpr_at_fpr"] = metrics.tpr_at_fpr(opn, mon, args.fpr)

    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("per_class_precision", "per_class_recall",
                                   "per_class_f1", "confusion", "support")}, indent=2, ensure_ascii=False))

    print("=" * 64)
    print(f"TEST RESULT  model={model_name}  split={args.split}  scenario={args.scenario}")
    print(f"accuracy={report['accuracy']:.4f}  f1_macro={report['f1_macro']:.4f}  "
          f"p_min={report['p_min']:.4f}")
    if report.get("ece") is not None:
        line = f"ece={report['ece']:.4f}"
        if args.calibrate and report.get("ece_calibrated") is not None:
            line += f"  ece_calibrated={report['ece_calibrated']:.4f}  T={report['temperature']:.2f}"
        print(line)
    if args.scenario == "open":
        print(f"r_precision={report['r_precision']:.4f}  "
              f"tpr@fpr={report['tpr_at_fpr']:.4f}  threshold={report['open_threshold']:.4f}")
    print("=" * 64)

    out = args.out or os.path.splitext(args.checkpoint)[0] + f"_{args.scenario}_{args.split}.json"
    with open(out, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
