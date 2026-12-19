"""Building blocks shared by the improved models."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def infer_mask(x):
    """Infer a validity mask from features that use 0 as padding.

    Accepts ``[B, C, L]`` (sequence features) or ``[B, C1, C2, W]`` (TAF).
    Returns ``[B, 1, *]`` float mask with 1 for valid positions.
    """
    if x.dim() == 4:  # [B, 3, 2, W]
        occ = (x.abs().sum(dim=1) > 0).any(dim=1)  # [B, W]
    elif x.dim() == 3:
        occ = x.abs().sum(dim=1) > 0  # [B, L]
    else:
        raise ValueError(f"unsupported feature rank: {x.dim()}")
    return occ.unsqueeze(1).float()


def align_mask(mask, length):
    """Resample a ``[B, 1, T]`` mask to ``length`` (max-pool = any-flag)."""
    if mask is None or mask.shape[-1] == length:
        return mask
    return F.adaptive_max_pool1d(mask, length)


class MaskedPool1d(nn.Module):
    """Mean/max pooling that ignores padded positions.

    With ``mode="mean_max"`` the output is ``2 * C`` (masked mean + masked max),
    which keeps the parameter count of the original flatten+FC head while making
    the representation invariant to trailing zeros.
    """

    def __init__(self, mode="mean_max"):
        super().__init__()
        assert mode in ("mean", "max", "mean_max")
        self.mode = mode

    def forward(self, x, mask=None):
        if mask is None:
            mean, mx = x.mean(-1), x.amax(-1)
        else:
            mask = align_mask(mask, x.shape[-1]).to(x.dtype)
            raw = mask.sum(-1)
            denom = raw.clamp(min=1.0)
            mean = (x * mask).sum(-1) / denom
            neg = torch.finfo(x.dtype).min
            mx = x.masked_fill(mask < 0.5, neg).amax(-1)
            mx = torch.where(raw > 0, mx, torch.zeros_like(mx))
        if self.mode == "mean":
            return mean
        if self.mode == "max":
            return mx
        return torch.cat([mean, mx], dim=1)


class SEBlock1d(nn.Module):
    """Squeeze-and-excitation over channels, with a masked squeeze."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv1d(channels, hidden, 1)
        self.fc2 = nn.Conv1d(hidden, channels, 1)

    def forward(self, x, mask=None):
        if mask is None:
            s = x.mean(-1, keepdim=True)
        else:
            mask = align_mask(mask, x.shape[-1]).to(x.dtype)
            s = (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1.0)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s


class MaskedConvBlock1d(nn.Module):
    """DF-style block (2 conv + BN + act + maxpool) with mask propagation + SE."""

    def __init__(self, in_c, out_c, kernel=8, pool=8, stride=4, dropout=0.1, activation="relu", use_se=True):
        super().__init__()
        act = nn.ELU if activation == "elu" else nn.ReLU
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel, 1, padding=pad, bias=False),
            nn.BatchNorm1d(out_c),
            act(inplace=True),
            nn.Conv1d(out_c, out_c, kernel, 1, padding=pad, bias=False),
            nn.BatchNorm1d(out_c),
            act(inplace=True),
        )
        self.pool = nn.MaxPool1d(pool, stride)
        self.drop = nn.Dropout(dropout)
        self.se = SEBlock1d(out_c) if use_se else None

    def forward(self, x, mask=None):
        x = self.drop(self.pool(self.net(x)))
        if mask is not None:
            mask = self.pool(mask)
        if self.se is not None:
            x = self.se(x, mask)
        return x, mask


class TemporalAttentionPool(nn.Module):
    """Attention pooling over time, ignoring padded steps."""

    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or max(16, dim // 4)
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask=None):
        # x: [B, T, D]
        att = self.score(x).squeeze(-1)  # [B, T]
        if mask is not None:
            m = mask[:, 0, :] if mask.dim() == 3 else mask
            att = att.masked_fill(m < 0.5, -1e4)
        w = att.softmax(dim=-1)
        return (x * w.unsqueeze(-1)).sum(dim=1)


class PrototypeHead(nn.Module):
    """Cosine classifier with an additive margin (CosFace).

    ``num_classes`` prototypes live in embedding space; the margin is only
    applied to the ground-truth logit during training.
    """

    def __init__(self, dim, num_classes, scale=16.0, margin=0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def cosine(self, emb):
        return F.normalize(emb, dim=1) @ F.normalize(self.weight, dim=1).t()

    def forward(self, emb, labels=None):
        cos = self.cosine(emb)
        if labels is not None and self.margin > 0:
            onehot = F.one_hot(labels, num_classes=cos.size(1)).to(cos.dtype)
            cos = cos - onehot * self.margin
        return cos * self.scale


class ModelEMA:
    """Exponential moving average over floating-point tensors (params + BN stats)."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply(self, model):
        self.backup = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.backup[k] = v.detach().clone()
                v.copy_(self.shadow[k].to(v.dtype))

    @torch.no_grad()
    def restore(self, model):
        for k, v in model.state_dict().items():
            if k in self.backup:
                v.copy_(self.backup[k])
        self.backup = {}


def warmup_cosine(optimizer, total_steps, warmup_ratio=0.05, min_ratio=0.01):
    """LR schedule: linear warmup then cosine decay to ``min_ratio``."""
    warmup = max(1, int(total_steps * warmup_ratio))

    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)
