"""NetCLR self-supervised pretraining (CPU-adapted: device is a flag, not .cuda())."""

import argparse
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from wflib import models
from wflib.tools import netclr_augmentor, netclr_pretrain
from wflib.tools.data_processor import length_align

fix_seed = 2024
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)


def main():
    parser = argparse.ArgumentParser(description="WFlib pretrain")
    parser.add_argument("--dataset", type=str, required=True, default="NCDrift_sup")
    parser.add_argument("--model", type=str, default="NetCLR")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--train_file", type=str, default="train")
    parser.add_argument("--train_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--checkpoints", type=str, default="./checkpoints/")
    parser.add_argument("--save_name", type=str, default="pretrain")
    parser.add_argument("--seq_len", type=int, default=5000)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    in_path = os.path.join("./datasets", args.dataset)
    ckp_path = os.path.join(args.checkpoints, args.dataset, args.model)
    os.makedirs(ckp_path, exist_ok=True)
    out_file = os.path.join(ckp_path, f"{args.save_name}.pth")

    data = np.load(os.path.join(in_path, f"{args.train_file}.npz"))
    train_X = np.sign(data["X"]).astype(np.int64)
    train_X = length_align(train_X, args.seq_len)
    train_y = data["y"]

    rng = np.random.RandomState(2024)
    sample_idx = rng.choice(len(train_X), size=min(1000, len(train_X)), replace=False)
    all_sizes = []
    for idx in sample_idx:
        for burst in netclr_augmentor.find_bursts(train_X[idx]):
            if burst[2] > 0:
                all_sizes.append(burst[2])
    max_outgoing_burst_size = max(2, int(max(all_sizes)) if all_sizes else 2)
    count, _ = np.histogram(all_sizes, bins=max(1, max_outgoing_burst_size - 1))
    pdf = count / count.sum()
    cdf = np.cumsum(pdf)
    augmentor = netclr_augmentor.Augmentor(
        max_outgoing_burst_size, list(range(1, max_outgoing_burst_size)), cdf)

    dataset = netclr_pretrain.PreTrainData(train_X, train_y, augmentor, 2)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, num_workers=args.num_workers)

    backbone = models.NetCLR(512)
    model = models.DFsimCLR(backbone, out_dim=128).to(device)
    optimizer = getattr(torch.optim, args.optimizer)(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train_loader), eta_min=0)
    netclr_pretrain.NetCLR(
        model=model, optimizer=optimizer, scheduler=scheduler, fp16_precision=False,
        num_epoches=args.train_epochs, batch_size=args.batch_size, temperature=0.5,
        out_file=out_file, device=device,
    ).train(train_loader)


if __name__ == "__main__":
    main()
