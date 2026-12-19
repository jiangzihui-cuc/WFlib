"""Generate a synthetic WF dataset so the pipeline runs without the Zenodo data.

Each class has its own burst structure (number of bursts, outgoing/incoming
burst sizes, inter-burst gaps); timestamps are cumulative and stored with sign.
"""

import argparse
import os

import numpy as np

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def gen_trace(rng, k, seq_len):
    # class-specific burst structure; DIR only keeps direction, so classes must
    # differ in how many packets/bursts arrive as well as in their timing.
    n_burst = 3 + (k % 6)
    out_mean = 1.0 + (k % 4)
    in_mean = 5.0 + 3.0 * (k % 5)
    gap_mean = 0.3 + 0.2 * (k % 4)

    t = 0.0
    packets = []
    for _ in range(n_burst):
        n_out = max(1, rng.poisson(out_mean))
        for _ in range(n_out):
            t += rng.exponential(0.02)
            packets.append(t)
        n_in = max(1, rng.poisson(in_mean * rng.lognormal(0, 0.25)))
        for _ in range(n_in):
            t += rng.exponential(0.05)
            packets.append(-t)
        t += rng.exponential(gap_mean)

    packets = np.array(packets[:seq_len], dtype=np.float32)
    trace = np.zeros(seq_len, dtype=np.float32)
    trace[: len(packets)] = packets
    return trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="synthetic")
    parser.add_argument("--classes", type=int, default=10)
    parser.add_argument("--per_class", type=int, default=150)
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--out_dir", type=str, default="./datasets")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    X, y = [], []
    for k in range(args.classes):
        for _ in range(args.per_class):
            X.append(gen_trace(rng, k, args.seq_len))
            y.append(k)
    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{args.name}.npz")
    np.savez(path, X=X, y=y)
    print(f"saved {path}: X={X.shape}, y={y.shape}, classes={len(np.unique(y))}")


if __name__ == "__main__":
    main()
