"""Holmes: faithful embedding baseline and a prototype-based improved version."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import PrototypeHead, TemporalAttentionPool, infer_mask


class _ConvBlock1d(nn.Module):
    def __init__(self, in_c, out_c, kernel=3, pool=None, dropout=0.3):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel, padding=pad),
            nn.BatchNorm1d(out_c),
            nn.ReLU(),
            nn.Conv1d(out_c, out_c, kernel, padding=pad),
            nn.BatchNorm1d(out_c),
            nn.ReLU(),
        )
        self.down = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else None
        self.pool = nn.MaxPool1d(pool) if pool else None
        self.drop = nn.Dropout(dropout) if pool else nn.Identity()

    def forward(self, x, mask=None):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        x = F.relu(out + res)
        if self.pool is not None:
            x = self.drop(self.pool(x))
            if mask is not None:
                mask = self.pool(mask)
        return x, mask


class _ConvBlock2d(nn.Module):
    def __init__(self, in_c, out_c, kernel=(3, 7), pool=(1, 3), dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel, padding="same"),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel, padding="same"),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
        )
        self.down = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else None
        self.pool = nn.MaxPool2d(pool)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        x = F.relu(out + res)
        x = self.drop(self.pool(x))
        if mask is not None:
            mask = F.max_pool1d(mask, self.pool.kernel_size[1])
        return x, mask


class _Encoder2d(nn.Module):
    def __init__(self, in_c=3, mid=32, out_c=64):
        super().__init__()
        self.b1 = _ConvBlock2d(in_c, mid, pool=(1, 3))
        self.b2 = _ConvBlock2d(mid, out_c, pool=(2, 2))

    def forward(self, x, mask=None):
        x, mask = self.b1(x, mask)
        x, mask = self.b2(x, mask)
        return x, mask


class _Encoder1d(nn.Module):
    def __init__(self, in_c=16, emb=128):
        super().__init__()
        channels = [128, 256, 512, emb]
        blocks, cur = [], in_c
        for i, c in enumerate(channels):
            blocks.append(_ConvBlock1d(cur, c, pool=3 if i < len(channels) - 1 else None))
            cur = c
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, mask=None):
        for block in self.blocks:
            x, mask = block(x, mask)
        return x, mask


class HolmesBaseline(nn.Module):
    """Upstream Holmes: [B,3,2,2000] -> 128-d embedding (trained with SupCon)."""

    task = "embed"
    needs_mask = False

    def __init__(self, num_classes=None, emb=128):
        super().__init__()
        self.emb = emb
        self.enc2d = _Encoder2d(3, 32, 64)
        self.enc1d = _Encoder1d(16, emb)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self._init_weights()

    def forward(self, x, mask=None, labels=None, return_emb=False):
        x, _ = self.enc2d(x)
        x = x.view(x.shape[0], 16, -1)
        x, _ = self.enc1d(x)
        emb = self.pool(x).squeeze(-1)
        if return_emb:
            return None, emb
        return emb

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


class HolmesPro(nn.Module):
    """Mask-aware Holmes with an end-to-end prototype classifier.

    * the validity mask follows both the 2D (time) pools and the 1D pools;
    * attention pooling replaces global average pooling;
    * class "balls" become learnable CosFace prototypes, so the embedding is
      trained to be separable instead of being post-processed by centroids.
    """

    task = "classify"
    needs_mask = True

    def __init__(self, num_classes, emb=128, scale=16.0, margin=0.2, aux_weight=0.5):
        super().__init__()
        self.emb_dim = emb
        self.aux_weight = aux_weight
        self.enc2d = _Encoder2d(3, 32, 64)
        self.enc1d = _Encoder1d(16, emb)
        self.pool = TemporalAttentionPool(emb)
        self.head = PrototypeHead(emb, num_classes, scale=scale, margin=margin)

    def forward_features(self, x, mask=None):
        if mask is None:
            mask = infer_mask(x)
        x, mask = self.enc2d(x, mask)           # [B,64,1,W/6], mask [B,1,W/6]
        x = x.view(x.shape[0], 16, -1)          # [B,16,4*(W/6)]
        factor = x.shape[-1] // mask.shape[-1]
        if factor > 1:
            mask = mask.repeat(1, 1, factor)
        x, mask = self.enc1d(x, mask)           # [B,128,T]
        x = x.transpose(1, 2)                   # [B,T,128]
        return self.pool(x, mask)

    def forward(self, x, mask=None, labels=None, return_emb=False):
        emb = self.forward_features(x, mask)
        logits = self.head(emb, labels)
        if return_emb:
            return logits, emb
        return logits


@torch.no_grad()
def compute_centroids(embeddings, labels, num_classes):
    dim = embeddings.shape[1]
    centroids = embeddings.new_zeros(num_classes, dim)
    for c in range(num_classes):
        sel = labels == c
        if sel.any():
            centroids[c] = embeddings[sel].mean(0)
    return centroids


def assign_by_centroids(embeddings, centroids):
    sim = F.normalize(embeddings, dim=1) @ F.normalize(centroids, dim=1).t()
    return sim.argmax(dim=1), sim.max(dim=1).values
