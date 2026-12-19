"""Per-class temporal attribution -> checkpoints/<dataset>/<model>/attr_<method>.npz"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wflib import models  # noqa: E402
from wflib.tools import analyzer, data_processor  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, default="Undefended")
    parser.add_argument("--model", type=str, default="DF")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--attr_method", type=str, default="DeepLiftShap")
    parser.add_argument("--in_file", type=str, default="train")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--save_name", type=str, default="base")
    args = parser.parse_args()

    ckp_path = os.path.join(args.checkpoints, args.dataset, args.model)
    out_file = os.path.join(ckp_path, f"attr_{args.attr_method}.npz")
    if os.path.exists(out_file):
        print(f"{out_file} has been generated.")
        return

    X, y = data_processor.load_data(
        os.path.join("./datasets", args.dataset, f"{args.in_file}.npz"),
        args.feature, args.seq_len, 1)
    num_classes = len(np.unique(y))
    model = getattr(models, args.model)(num_classes)
    model.load_state_dict(torch.load(os.path.join(ckp_path, f"{args.save_name}.pth"), map_location="cpu"))
    model.to(args.device)

    attr_values = analyzer.feature_attr(model, args.attr_method, X, y, num_classes)
    np.savez(out_file, attr_values=attr_values)
    print(f"saved {out_file}: {attr_values.shape}")


if __name__ == "__main__":
    main()
