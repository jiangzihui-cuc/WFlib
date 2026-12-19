"""ARES (S&P'23): local dilated CNN + Top-M sparse multi-head self-attention."""

import torch
import torch.nn as nn


class _ConvBlock1d(nn.Module):
    def __init__(self, in_c, out_c, k=7):
        super(_ConvBlock1d, self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_c, out_c, k, padding="same", dilation=1),
            nn.BatchNorm1d(out_c),
            nn.ReLU(),
            nn.Conv1d(out_c, out_c, k, padding="same", dilation=1),
            nn.BatchNorm1d(out_c),
            nn.ReLU(),
        )
        self.down = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else None

    def forward(self, x):
        out = self.net(x)
        res = x if self.down is None else self.down(x)
        return out + res


class LocalProfiling(nn.Module):
    def __init__(self, in_channels=8, out_channels=256):
        super(LocalProfiling, self).__init__()
        channels = [32, 64, 128, out_channels]
        layers, in_c = [], in_channels
        for i, c in enumerate(channels):
            layers += [_ConvBlock1d(in_c, c), nn.MaxPool1d(8, stride=4), nn.Dropout(0.1)]
            in_c = c
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class TopMAttention(nn.Module):
    def __init__(self, dim=256, heads=8, top_m=20):
        super(TopMAttention, self).__init__()
        self.heads, self.dim, self.top_m = heads, dim, top_m
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(b, n, self.heads, self.dim // self.heads).transpose(1, 2) for t in (q, k, v)]
        attn = (q @ k.transpose(-2, -1)) * (self.dim // self.heads) ** -0.5
        m = min(self.top_m, n)
        top = attn.topk(m, dim=-1).indices
        mask = torch.zeros_like(attn, dtype=torch.bool).scatter_(-1, top, True)
        attn = attn.masked_fill(~mask, float("-inf"))
        out = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, n, self.dim)
        return self.proj(out)


class _MHSABlock(nn.Module):
    def __init__(self, dim=256, heads=8, ff=1024, top_m=20):
        super(_MHSABlock, self).__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = TopMAttention(dim, heads, top_m)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Dropout(0.1), nn.Linear(ff, dim))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ARES(nn.Module):
    def __init__(self, num_classes):
        super(ARES, self).__init__()
        self.local = LocalProfiling(8, 256)
        self.pos_embed = nn.Parameter(torch.zeros(1, 29, 256))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.Sequential(*[_MHSABlock() for _ in range(4)])
        self.head = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.local(x).transpose(1, 2)     # [B, 29, 256]
        x = self.blocks(x + self.pos_embed)
        return self.head(x.mean(dim=1))
