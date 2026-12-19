"""Stratified 81/9/10 split, mirrors upstream dataset_split.py."""

import argparse
import os

import numpy as np
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, default="Undefended")
    parser.add_argument("--use_stratify", type=str, default="True")
    args = parser.parse_args()

    in_path = os.path.join("./datasets", f"{args.dataset}.npz")
    data = np.load(in_path)
    X, y = data["X"], data["y"]
    num_classes = len(np.unique(y))
    assert num_classes == int(y.max()) + 1, "Labels are not continuous"
    print(f"X={X.shape}, y={y.shape}, num_classes={num_classes}")

    stratify = y if args.use_stratify == "True" else None
    train_X, test_X, train_y, test_y = train_test_split(
        X, y, train_size=0.9, random_state=2024, stratify=stratify)
    stratify = train_y if args.use_stratify == "True" else None
    train_X, valid_X, train_y, valid_y = train_test_split(
        train_X, train_y, train_size=0.9, random_state=2024, stratify=stratify)

    out_dir = os.path.join("./datasets", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    for name, (a, b) in {
        "train": (train_X, train_y),
        "valid": (valid_X, valid_y),
        "test": (test_X, test_y),
    }.items():
        np.savez(os.path.join(out_dir, f"{name}.npz"), X=a, y=b)
        print(f"{name}: X={a.shape}, y={b.shape}")


if __name__ == "__main__":
    main()
