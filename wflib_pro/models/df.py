"""Deep Fingerprinting: faithful baseline and a mask-aware improved version."""

import torch
import torch.nn as nn

from ..modules import MaskedConvBlock1d, MaskedPool1d, infer_mask


class _ConvBlock(nn.Module):
    """Upstream DF block (kept byte-for-byte in spirit for the baseline)."""

    def __init__(self, in_c, out_c, kernel=8, pool=8, stride=4, dropout=0.1, activation="relu"):
        super().__init__()
        act = nn.ELU if activation == "elu" else nn.ReLU
        self.block = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel, 1, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_c),
            act(inplace=True),
            nn.Conv1d(out_c, out_c, kernel, 1, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(out_c),
            act(inplace=True),
            nn.MaxPool1d(pool, stride),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class DFBaseline(nn.Module):
    """Original DF: flatten of the 18-step feature map + 512-512 head."""

    task = "classify"
    needs_mask = False

    def __init__(self, num_classes, dropout=0.1):
        super().__init__()
        widths = [32, 64, 128, 256]
        self.features = nn.Sequential(
            _ConvBlock(1, widths[0], activation="elu", dropout=dropout),
            _ConvBlock(widths[0], widths[1], dropout=dropout),
            _ConvBlock(widths[1], widths[2], dropout=dropout),
            _ConvBlock(widths[2], widths[3], dropout=dropout),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(widths[3] * 18, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.7),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, mask=None, labels=None, return_emb=False):
        feat = self.features(x)
        logits = self.classifier(feat)
        if return_emb:
            return logits, feat.flatten(1)
        return logits


class DFPro(nn.Module):
    """Mask-aware DF.

    Changes vs. baseline:
      * every block propagates the validity mask through its 4x pooling;
      * masked mean+max pooling replaces the position-sensitive flatten;
      * squeeze-and-excitation recalibrates channels using valid positions only;
      * much smaller head (the 4608-d flatten is gone), i.e. fewer parameters.
    """

    task = "classify"
    needs_mask = True

    def __init__(self, num_classes, dropout=0.1, head_hidden=1024, use_se=True):
        super().__init__()
        widths = [32, 64, 128, 256]
        blocks, in_c = [], 1
        for i, w in enumerate(widths):
            blocks.append(MaskedConvBlock1d(
                in_c, w, kernel=8, pool=8, stride=4, dropout=dropout,
                activation="elu" if i == 0 else "relu", use_se=use_se,
            ))
            in_c = w
        self.blocks = nn.ModuleList(blocks)
        self.pool = MaskedPool1d("mean_max")
        self.head = nn.Sequential(
            nn.Linear(widths[-1] * 2, head_hidden, bias=False),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(head_hidden, num_classes),
        )

    def forward_features(self, x, mask=None):
        if mask is None:
            mask = infer_mask(x)
        for block in self.blocks:
            x, mask = block(x, mask)
        return self.pool(x, mask)

    def forward(self, x, mask=None, labels=None, return_emb=False):
        emb = self.forward_features(x, mask)
        logits = self.head(emb)
        if return_emb:
            return logits, emb
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
