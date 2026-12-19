"""BAPM (ACSAC'21): block tokens + one single-head Transformer per tab."""

import torch
import torch.nn as nn


class BAPM(nn.Module):
    def __init__(self, num_classes=100, num_tab=1):
        super(BAPM, self).__init__()
        filters_num = [32, 64, 128]
        kernels_size = [5, 5, 5]
        pool_size = [8, 8, 8]
        layers, in_c = [], 1
        for f, k, p in zip(filters_num, kernels_size, pool_size):
            layers += [
                nn.Conv1d(in_c, f, k),
                nn.BatchNorm1d(f),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(p),
                nn.Dropout(0.2),
            ]
            in_c = f
        self.feature = nn.Sequential(*layers)          # 8500 -> 16 steps
        self.one_heads = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(d_model=128, nhead=1, dim_feedforward=256, batch_first=True)
                for _ in range(num_tab)
            ]
        )
        self.fc = nn.Linear(2048, num_classes)
        self.time_step = 16

    def forward(self, x):
        x = self.feature(x)                    # [B, 128, 16]
        x = x.view(x.size(0), -1)              # [B, 2048]
        outs = []
        for head in self.one_heads:
            h = x.view(x.size(0), self.time_step, 128)
            h = head(h).flatten(1)             # [B, 2048]
            outs.append(self.fc(h).unsqueeze(1))
        return torch.cat(outs, dim=1).mean(1)
