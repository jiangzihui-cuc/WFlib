"""Holmes early-stage protocol: truncate test traces at p% of their load time."""

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, default="Undefended")
    args = parser.parse_args()

    path = os.path.join("./datasets", args.dataset, "test.npz")
    data = np.load(path)
    X, y = data["X"], data["y"]
    feat_length = X.shape[1]
    abs_X = np.abs(X)

    for percent in range(10, 101, 10):
        out_path = os.path.join("./datasets", args.dataset, f"test_p{percent}.npz")
        if os.path.exists(out_path):
            print(f"{out_path} has been generated.")
            continue
        new_X = np.zeros_like(X)
        for idx in range(X.shape[0]):
            loading_time = abs_X[idx].max()
            threshold = loading_time * percent / 100.0
            valid_len = int(np.sum((abs_X[idx] > 0) & (abs_X[idx] <= threshold)))
            new_X[idx, :valid_len] = X[idx, :valid_len]
        np.savez(out_path, X=new_X, y=y)
        print(f"saved {out_path}: X={new_X.shape}")


if __name__ == "__main__":
    main()
