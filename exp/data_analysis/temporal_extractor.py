"""2 x 1000 outgoing/incoming arrival-time histogram (Holmes temporal probe)."""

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
    parser.add_argument("--feat_length", type=int, default=1000)
    args = parser.parse_args()

    X, y = data_processor.load_data(
        os.path.join("./datasets", args.dataset, f"{args.in_file}.npz"),
        "Origin", args.seq_len, 1)
    temporal = data_processor.extract_temporal_feature(X, feat_length=args.feat_length)
    out = os.path.join("./datasets", args.dataset, f"temporal_{args.in_file}.npz")
    np.savez(out, X=temporal, y=y)
    print(f"saved {out}: X={temporal.shape}, y={y.shape}")


if __name__ == "__main__":
    main()
