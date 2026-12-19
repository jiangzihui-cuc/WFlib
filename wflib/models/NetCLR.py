"""NetCLR (CCS'23): SimCLR-style backbone + projection head for pretraining."""

import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, first=False):
        super(_ConvBlock, self).__init__()
        self.first = first
        self.conv1 = nn.Conv1d(in_c, out_c, 8, 1)
        self.conv2 = nn.Conv1d(out_c, out_c, 8, 1)
        self.bn = nn.BatchNorm1d(out_c)
        self.pool = nn.MaxPool1d(8, 4, padding=2, ceil_mode=True)
        self.drop = nn.Dropout(0.1)

    def _act(self, x):
        return F.elu(x) if self.first else F.relu(x)

    def forward(self, x):
        x = self._act(self.conv1(F.pad(x, (3, 4))))
        x = self._act(self.bn(self.conv2(F.pad(x, (3, 4)))))
        return self.drop(self.pool(x))


class NetCLR(nn.Module):
    """[B,1,5000] -> 4 blocks (32/64/128/256, 20 steps) -> 5120 -> out_dim."""

    def __init__(self, out_dim):
        super(NetCLR, self).__init__()
        channels = [1, 32, 64, 128, 256]
        self.feature = nn.Sequential(
            *[_ConvBlock(channels[i], channels[i + 1], first=(i == 0)) for i in range(4)]
        )
        self.fc = nn.Linear(5120, out_dim)
        self.weight_init()

    def forward(self, x):
        x = self.feature(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def weight_init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()


class DFsimCLR(nn.Module):
    """Wrap a NetCLR backbone and swap ``fc`` for a 2-layer projection head."""

    def __init__(self, backbone, out_dim):
        super(DFsimCLR, self).__init__()
        self.backbone = backbone
        self.backbone.fc = nn.Sequential(
            nn.Linear(5120, 5120),
            nn.BatchNorm1d(5120),
            nn.ReLU(),
            nn.Linear(5120, out_dim),
        )
        self.backbone.weight_init()

    def forward(self, x):
        return self.backbone(x)
