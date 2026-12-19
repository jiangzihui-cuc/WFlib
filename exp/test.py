"""Evaluation entry point, mirrors upstream exp/test.py (same flags)."""

import argparse
import os
import random
import warnings

import numpy as np
import torch

import _bootstrap  # noqa: F401
from wflib import models
from wflib.tools import data_processor, model_utils

warnings.filterwarnings("ignore")

fix_seed = 2024
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)


def build_parser():
    parser = argparse.ArgumentParser(description="WFlib")
    parser.add_argument("--dataset", type=str, required=True, default="CW")
    parser.add_argument("--model", type=str, required=True, default="DF")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_tabs", type=int, default=1)
    parser.add_argument("--scenario", type=str, default="Closed-world",
                        help="Attack scenario, options=[Closed-world, Open-world]")
    parser.add_argument("--valid_file", type=str, default="valid")
    parser.add_argument("--test_file", type=str, default="test")
    parser.add_argument("--feature", type=str, default="DIR")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_method", type=str, default="common",
                        help="options=[common, kNN, Holmes]")
    parser.add_argument("--eval_metrics", nargs="+", required=True, type=str)
    parser.add_argument("--log_path", type=str, default="./logs/")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--load_name", type=str, default="base")
    parser.add_argument("--result_file", type=str, default="result")
    return parser


def main():
    args = build_parser().parse_args()
    if args.device.startswith("cuda"):
        assert torch.cuda.is_available(), f"The specified device {args.device} does not exist"
    device = torch.device(args.device)

    in_path = os.path.join("./datasets", args.dataset)
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"The dataset path does not exist: {in_path}")
    log_path = os.path.join(args.log_path, args.dataset, args.model)
    ckp_path = os.path.join(args.checkpoints, args.dataset, args.model)
    os.makedirs(log_path, exist_ok=True)
    out_file = os.path.join(log_path, f"{args.result_file}.json")

    print("loading test file: ", os.path.join(in_path, f"{args.test_file}.npz"))
    valid_X, valid_y = data_processor.load_data(
        os.path.join(in_path, f"{args.valid_file}.npz"), args.feature, args.seq_len, args.num_tabs)
    test_X, test_y = data_processor.load_data(
        os.path.join(in_path, f"{args.test_file}.npz"), args.feature, args.seq_len, args.num_tabs)

    if args.num_tabs == 1:
        num_classes = len(np.unique(test_y))
    else:
        num_classes = test_y.shape[1]

    print(f"Valid: X={valid_X.shape}, y={valid_y.shape}")
    print(f"Test: X={test_X.shape}, y={test_y.shape}")
    print(f"num_classes: {num_classes}")

    valid_iter = data_processor.load_iter(valid_X, valid_y, args.batch_size, False, args.num_workers)
    test_iter = data_processor.load_iter(test_X, test_y, args.batch_size, False, args.num_workers)

    if args.model in ["BAPM", "TMWF"]:
        model = getattr(models, args.model)(num_classes, args.num_tabs)
    else:
        model = getattr(models, args.model)(num_classes)

    model.load_state_dict(torch.load(os.path.join(ckp_path, f"{args.load_name}.pth"), map_location="cpu"))
    model.to(device)

    model_utils.model_eval(
        model, test_iter, valid_iter, args.eval_method, args.eval_metrics, out_file,
        num_classes, ckp_path, args.scenario, args.num_tabs, device,
    )


if __name__ == "__main__":
    main()
