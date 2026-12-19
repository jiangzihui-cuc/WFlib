"""Generate synthetic WF traces (closed- or open-world) and split them 81/9/10.

The generator gives every monitored class its own burst structure (number of
bursts, incoming/outgoing burst sizes, inter-burst gaps). Open-world samples are
drawn from random parameters that match no monitored class.
"""

import argparse
import os

import numpy as np
from sklearn.model_selection import train_test_split


def _build(rng, seq_len, n_burst, out_mean, in_mean, gap_mean):
    t, packets = 0.0, []
    for _ in range(n_burst):
        for _ in range(max(1, rng.poisson(out_mean))):
            t += rng.exponential(0.02)
            packets.append(t)
        for _ in range(max(1, rng.poisson(in_mean * rng.lognormal(0, 0.25)))):
            t += rng.exponential(0.05)
            packets.append(-t)
        t += rng.exponential(gap_mean)
    packets = np.asarray(packets[:seq_len], dtype=np.float32)
    trace = np.zeros(seq_len, dtype=np.float32)
    trace[:len(packets)] = packets
    return trace


def gen_monitored(rng, k, seq_len):
    return _build(rng, seq_len,
                  n_burst=3 + (k % 6),
                  out_mean=1.0 + (k % 4),
                  in_mean=5.0 + 3.0 * (k % 5),
                  gap_mean=0.3 + 0.2 * (k % 4))


def gen_open(rng, seq_len):
    return _build(rng, seq_len,
                  n_burst=rng.randint(3, 10),
                  out_mean=rng.uniform(1.0, 4.0),
                  in_mean=rng.uniform(5.0, 18.0),
                  gap_mean=rng.uniform(0.3, 1.2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="synthetic")
    p.add_argument("--classes", type=int, default=10)
    p.add_argument("--per-class", type=int, default=120)
    p.add_argument("--seq-len", type=int, default=5000)
    p.add_argument("--open-world", action="store_true")
    p.add_argument("--open-per-class", type=int, default=12)
    p.add_argument("--root", default="./datasets")
    p.add_argument("--seed", type=int, default=2024)
    args = p.parse_args()

    rng = np.random.RandomState(args.seed)
    X, y = [], []
    for k in range(args.classes):
        for _ in range(args.per_class):
            X.append(gen_monitored(rng, k, args.seq_len))
            y.append(k)
    if args.open_world:
        n_open = args.open_per_class * args.classes
        for _ in range(n_open):
            X.append(gen_open(rng, args.seq_len))
            y.append(args.classes)  # open label = num monitored classes

    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    os.makedirs(args.root, exist_ok=True)
    np.savez(os.path.join(args.root, f"{args.name}.npz"), X=X, y=y)
    out_dir = os.path.join(args.root, args.name)
    os.makedirs(out_dir, exist_ok=True)

    train_X, test_X, train_y, test_y = train_test_split(
        X, y, train_size=0.9, random_state=2024, stratify=y)
    train_X, valid_X, train_y, valid_y = train_test_split(
        train_X, train_y, train_size=0.9, random_state=2024, stratify=train_y)
    for split, a, b in (("train", train_X, train_y), ("valid", valid_X, valid_y), ("test", test_X, test_y)):
        np.savez(os.path.join(out_dir, f"{split}.npz"), X=a, y=b)
        print(f"{args.name}/{split}: X={a.shape} y={b.shape}")
    print(f"classes={len(np.unique(y))} (open label = {args.classes if args.open_world else 'n/a'})")


if __name__ == "__main__":
    main()
