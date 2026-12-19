"""Training entry point, mirrors upstream exp/train.py (same flags)."""

import argparse
import os
import random
import sys

import numpy as np
import torch

import _bootstrap  # noqa: F401  (path setup)
from wflib import models
from wflib.tools import data_processor, model_utils

fix_seed = 2024
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)


def build_parser():
    parser = argparse.ArgumentParser(description="WFlib")
    parser.add_argument("--dataset", type=str, required=True, default="CW", help="Dataset name")
    parser.add_argument("--model", type=str, required=True, default="DF", help="Model name")
    parser.add_argument("--device", type=str, default="cpu", help="Device, options=[cpu, cuda, cuda:x]")
    parser.add_argument("--num_tabs", type=int, default=1, help="Maximum number of tabs opened by users")
    parser.add_argument("--train_file", type=str, default="train", help="Train file")
    parser.add_argument("--valid_file", type=str, default="valid", help="Valid file")
    parser.add_argument("--feature", type=str, default="DIR",
                        help="Feature type, options=[DIR, DT, DT2, TAM, TAF, MTAF]")
    parser.add_argument("--seq_len", type=int, default=5000, help="Input sequence length")
    parser.add_argument("--num_workers", type=int, default=0, help="Data loader num workers")
    parser.add_argument("--train_epochs", type=int, default=30, help="Train epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size of train input data")
    parser.add_argument("--learning_rate", type=float, default=2e-3, help="Optimizer learning rate")
    parser.add_argument("--optimizer", type=str, default="Adam", help="Optimizer")
    parser.add_argument("--loss", type=str, default="CrossEntropyLoss", help="Loss function")
    parser.add_argument("--lradj", type=str, default="None", help="adjust learning rate, option=[None, StepLR]")
    parser.add_argument("--eval_metrics", nargs="+", required=True, type=str,
                        help="options=[Accuracy, Precision, Recall, F1-score, P@min, r-Precision]")
    parser.add_argument("--save_metric", type=str, default="F1-score", help="model selection metric on valid")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/", help="Location of model checkpoints")
    parser.add_argument("--load_file", type=str, default=None, help="The pre-trained model file")
    parser.add_argument("--save_name", type=str, default="base", help="Name used to save the model")
    return parser


def main():
    args = build_parser().parse_args()
    if args.device.startswith("cuda"):
        assert torch.cuda.is_available(), f"The specified device {args.device} does not exist"
    device = torch.device(args.device)

    in_path = os.path.join("./datasets", args.dataset)
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"The dataset path does not exist: {in_path}")
    ckp_path = os.path.join(args.checkpoints, args.dataset, args.model)
    os.makedirs(ckp_path, exist_ok=True)

    out_file = os.path.join(ckp_path, f"{args.save_name}.pth")
    if os.path.exists(out_file):
        print(f"{out_file} has been generated.")
        sys.exit(1)

    print("loading train file: ", os.path.join(in_path, f"{args.train_file}.npz"))
    train_X, train_y = data_processor.load_data(
        os.path.join(in_path, f"{args.train_file}.npz"), args.feature, args.seq_len, args.num_tabs)
    valid_X, valid_y = data_processor.load_data(
        os.path.join(in_path, f"{args.valid_file}.npz"), args.feature, args.seq_len, args.num_tabs)

    if args.num_tabs == 1:
        num_classes = len(np.unique(train_y))
        assert num_classes == int(train_y.max()) + 1, "Labels are not continuous"
    else:
        num_classes = train_y.shape[1]

    print(f"Train: X={train_X.shape}, y={train_y.shape}")
    print(f"Valid: X={valid_X.shape}, y={valid_y.shape}")
    print(f"num_classes: {num_classes}")

    train_iter = data_processor.load_iter(train_X, train_y, args.batch_size, True, args.num_workers)
    valid_iter = data_processor.load_iter(valid_X, valid_y, args.batch_size, False, args.num_workers)

    if args.model in ["BAPM", "TMWF"]:
        model = getattr(models, args.model)(num_classes, args.num_tabs)
    elif args.model in ["NetCLR"]:
        model = getattr(models, args.model)(num_classes)
    else:
        model = getattr(models, args.model)(num_classes)
    optimizer = getattr(torch.optim, args.optimizer)(model.parameters(), lr=args.learning_rate)

    if args.load_file is None:
        print("No pre-trained model")
    else:
        print("Loading the pretrained model in ", args.load_file)
        checkpoint = torch.load(args.load_file, map_location="cpu")
        for k in list(checkpoint.keys()):
            if k.startswith("backbone."):
                if not k.startswith("backbone.fc"):
                    checkpoint[k[len("backbone."):]] = checkpoint[k]
                del checkpoint[k]
        log = model.load_state_dict(checkpoint, strict=False)
        assert log.missing_keys == ["fc.weight", "fc.bias"], log.missing_keys
    model.to(device)

    model_utils.model_train(
        model, optimizer, train_iter, valid_iter, args.loss, args.save_metric,
        args.eval_metrics, args.train_epochs, out_file, num_classes,
        args.num_tabs, device, args.lradj,
    )


if __name__ == "__main__":
    main()
