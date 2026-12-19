"""Holmes offline augmentation: truncate each trace inside its class-specific
loading window (30%-60% of cumulative attribution mass), 2 augmented copies."""

import argparse
import os

import numpy as np


def get_effective_ranges(temporal_data):
    num_classes, feat_len = temporal_data.shape
    ranges = {}
    for web in range(num_classes):
        cdf = np.cumsum(temporal_data[web])
        if cdf.max() <= 0:
            ranges[web] = (1, 99)
            continue
        cdf = cdf / cdf.max()
        lower = int(np.searchsorted(cdf, 0.30, side="right") * 100 // feat_len)
        upper = int(np.searchsorted(cdf, 0.60, side="right") * 100 // feat_len)
        lower = max(1, min(lower, 98))
        upper = max(lower + 1, min(upper, 99))
        ranges[web] = (lower, upper)
    return ranges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, default="Undefended")
    parser.add_argument("--model", type=str, default="RF")
    parser.add_argument("--in_file", type=str, default="train")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--attr_method", type=str, default="DeepLiftShap")
    args = parser.parse_args()
    np.random.seed(2024)  # determinism (upstream relies on the process-wide RNG)

    out_path = os.path.join("./datasets", args.dataset, f"aug_{args.in_file}.npz")
    if os.path.exists(out_path):
        print(f"{out_path} has been generated.")
        return

    attr_file = os.path.join(args.checkpoints, args.dataset, args.model, f"attr_{args.attr_method}.npz")
    temporal_data = np.load(attr_file)["attr_values"]
    ranges = get_effective_ranges(temporal_data)
    print("effective ranges:", ranges)

    data = np.load(os.path.join("./datasets", args.dataset, f"{args.in_file}.npz"))
    X, y = data["X"], data["y"]
    feat_length = X.shape[1]
    abs_X = np.abs(X)

    new_X, new_y = [], []
    for idx in range(X.shape[0]):
        loading_time = abs_X[idx].max()
        lower, upper = ranges[int(y[idx])]
        for _ in range(2):
            p = np.random.randint(lower, upper)
            threshold = loading_time * p / 100.0
            valid_len = int(np.sum((abs_X[idx] > 0) & (abs_X[idx] <= threshold)))
            row = np.zeros(feat_length, dtype=X.dtype)
            row[:valid_len] = X[idx, :valid_len]
            new_X.append(row)
            new_y.append(y[idx])
        new_X.append(X[idx])
        new_y.append(y[idx])

    np.savez(out_path, X=np.stack(new_X), y=np.array(new_y))
    print(f"saved {out_path}: X={np.stack(new_X).shape}")


if __name__ == "__main__":
    main()
