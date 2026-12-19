"""Precompute TAF tensors for a dataset split.

    python exp/preprocess.py --dataset synthetic_open --splits train valid test
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wflib_pro.features import build_taf  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--root", default="./datasets")
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    p.add_argument("--seq_len", type=int, default=2000, help="TAF time windows to keep")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    for split in args.splits:
        in_path = os.path.join(args.root, args.dataset, f"{split}.npz")
        out_path = os.path.join(args.root, args.dataset, f"taf_{split}.npz")
        if not os.path.exists(in_path):
            raise FileNotFoundError(in_path)
        data = np.load(in_path)
        X, y = data["X"], data["y"]
        taf = build_taf(X, seq_len=args.seq_len, verbose=args.verbose)
        np.savez(out_path, X=taf, y=y)
        print(f"saved {out_path}: X={taf.shape}")


if __name__ == "__main__":
    main()
