"""MTAF features for ARES (8 x 8000: 8 statistics per 20 ms window)."""

import argparse
import os

import numpy as np

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wflib.tools import data_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, default="Undefended")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--in_file", type=str, default="train")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    path = os.path.join("./datasets", args.dataset, f"{args.in_file}.npz")
    data = np.load(path)
    X, y = data["X"], data["y"]
    X = data_processor.length_align(X, args.seq_len)
    MTAF = data_processor.extract_MTAF(X, num_workers=args.workers)
    out = os.path.join("./datasets", args.dataset, f"mtaf_{args.in_file}.npz")
    np.savez(out, X=MTAF, y=y)
    print(f"saved {out}: X={MTAF.shape}, y={y.shape}")


if __name__ == "__main__":
    main()
