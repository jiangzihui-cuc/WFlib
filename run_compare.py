"""One-command comparison: baseline vs improved, on synthetic data.

    python run_compare.py            # ~15 min on CPU
    python run_compare.py --quick    # 2 epochs, ~4 min
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(cmd):
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("OMP_NUM_THREADS", "6")
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    print(f"  [exit={rc} {time.time() - t0:.1f}s]", flush=True)
    if rc != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def read_json(path):
    with open(path) as fp:
        return json.load(fp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--per-class", type=int, default=120)
    p.add_argument("--epochs-df", type=int, default=10)
    p.add_argument("--epochs-holmes", type=int, default=8)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.quick:
        args.epochs_df = args.epochs_holmes = 2
        args.per_class = 80

    # 1) data -------------------------------------------------------------
    run([PY, "exp/make_synthetic.py", "--name", "synthetic", "--classes", "10",
         "--per-class", str(args.per_class)])
    run([PY, "exp/make_synthetic.py", "--name", "synthetic_open", "--classes", "10",
         "--per-class", str(args.per_class), "--open-world", "--open-per-class", "10"])
    run([PY, "exp/preprocess.py", "--dataset", "synthetic_open", "--splits", "train", "valid", "test"])

    # 2) DF baseline vs improved ------------------------------------------
    df_common = ["--dataset", "synthetic", "--feature", "DIR", "--seq_len", "5000",
                 "--batch_size", "128", "--lr", "2e-3", "--optimizer", "AdamW",
                 "--epochs", str(args.epochs_df), "--device", args.device]
    run([PY, "exp/train.py", *df_common, "--model", "DFBase", "--trunc_prob", "0", "--save_name", "base"])
    run([PY, "exp/test.py", "--checkpoint", "runs/synthetic/DFBase/base.pt",
         "--scenario", "closed", "--device", args.device])
    run([PY, "exp/train.py", *df_common, "--model", "DFPro", "--trunc_prob", "0.5", "--save_name", "pro"])
    run([PY, "exp/test.py", "--checkpoint", "runs/synthetic/DFPro/pro.pt",
         "--scenario", "closed", "--device", args.device])

    # 3) Holmes baseline vs improved (open world) --------------------------
    hm_common = ["--dataset", "synthetic_open", "--feature", "TAF", "--seq_len", "2000",
                 "--batch_size", "32", "--lr", "5e-4", "--optimizer", "AdamW",
                 "--epochs", str(args.epochs_holmes), "--device", args.device]
    run([PY, "exp/train.py", *hm_common, "--model", "HolmesBase", "--trunc_prob", "0",
         "--save_name", "base"])
    run([PY, "exp/test.py", "--checkpoint", "runs/synthetic_open/HolmesBase/base.pt",
         "--scenario", "open", "--calibrate", "--device", args.device])
    run([PY, "exp/train.py", *hm_common, "--model", "HolmesPro", "--trunc_prob", "0.5",
         "--aux_weight", "0.5", "--save_name", "pro"])
    run([PY, "exp/test.py", "--checkpoint", "runs/synthetic_open/HolmesPro/pro.pt",
         "--scenario", "open", "--calibrate", "--device", args.device])
    run([PY, "exp/eval_anytime.py", "--checkpoint", "runs/synthetic_open/HolmesPro/pro.pt",
         "--scenario", "open", "--device", args.device])

    # 4) summary -----------------------------------------------------------
    table = [
        ("DFBase (closed)", "runs/synthetic/DFBase/base_closed_test.json", "accuracy"),
        ("DFPro  (closed)", "runs/synthetic/DFPro/pro_closed_test.json", "accuracy"),
        ("HolmesBase (open)", "runs/synthetic_open/HolmesBase/base_open_test.json", "accuracy"),
        ("HolmesPro  (open)", "runs/synthetic_open/HolmesPro/pro_open_test.json", "accuracy"),
    ]
    print("\n" + "=" * 72)
    print(f"{'run':22s} {'acc':>7s} {'f1':>7s} {'r-Prec':>8s} {'ECE':>7s} {'time(s)':>8s}")
    print("-" * 72)
    for name, path, _ in table:
        if not os.path.exists(path):
            print(f"{name:22s} (missing {path})")
            continue
        r = read_json(path)
        train_json = os.path.splitext(path)[0].replace("_closed_test", "").replace("_open_test", "") + ".json"
        secs = read_json(train_json)["total_time_s"] if os.path.exists(train_json) else float("nan")
        print(f"{name:22s} {r['accuracy']:7.4f} {r.get('f1_macro', float('nan')):7.4f} "
              f"{r.get('r_precision', float('nan')):8.4f} {str(r.get('ece')):>7s} {secs:8.1f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
