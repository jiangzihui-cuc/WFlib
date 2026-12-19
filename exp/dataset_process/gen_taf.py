"""TAF features for Holmes (3 x 2 x 2000: counts/bursts/mean burst size x direction)."""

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
    TAF = data_processor.extract_TAF(X, num_workers=args.workers)
    out = os.path.join("./datasets", args.dataset, f"taf_{args.in_file}.npz")
    np.savez(out, X=TAF, y=y)
    print(f"saved {out}: X={TAF.shape}, y={y.shape}")


if __name__ == "__main__":
    main()
