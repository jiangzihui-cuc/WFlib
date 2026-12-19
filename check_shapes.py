"""Sanity check: every reproduced model consumes its documented input shape.

    python check_shapes.py
"""

import torch

from wflib import models

CASES = [
    ("AWF", (2, 1, 3000), dict(num_classes=10)),
    ("DF", (2, 1, 5000), dict(num_classes=10)),
    ("TikTok", (2, 1, 5000), dict(num_classes=10)),
    ("TF", (2, 1, 5000), dict(num_classes=10)),
    ("VarCNN", (2, 2, 5000), dict(num_classes=10)),
    ("RF", (2, 1, 2, 1800), dict(num_classes=10)),
    ("MultiTabRF", (2, 1, 2, 1800), dict(num_classes=10)),
    ("Holmes", (2, 3, 2, 2000), dict(num_classes=10)),
    ("BAPM", (2, 1, 8500), dict(num_classes=10, num_tab=2)),
    ("TMWF", (2, 1, 30720), dict(num_classes=10, num_tab=2)),
    ("ARES", (2, 8, 8000), dict(num_classes=10)),
]


def main():
    print(f"{'model':11s} {'input':20s} {'output':12s} {'params':>10s}")
    for name, shape, kwargs in CASES:
        model = getattr(models, name)(**kwargs).eval()
        with torch.no_grad():
            out = model(torch.zeros(*shape))
        n = sum(p.numel() for p in model.parameters())
        print(f"{name:11s} {str(shape):20s} {str(tuple(out.shape)):12s} {n/1e3:9.1f}k")

    clr = models.DFsimCLR(models.NetCLR(512), out_dim=128).eval()
    with torch.no_grad():
        out = clr(torch.zeros(2, 1, 5000))
    print(f"{'NetCLR':11s} {str((2, 1, 5000)):20s} {str(tuple(out.shape)):12s}")


if __name__ == "__main__":
    main()
