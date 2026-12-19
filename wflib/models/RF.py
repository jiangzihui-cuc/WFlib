"""Robust Fingerprinting (USENIX Sec'23): TAM as an image, Conv2d + Conv1d + GAP."""

import math

import torch.nn as nn


class RF(nn.Module):
    def __init__(self, num_classes=100):
        super(RF, self).__init__()
        self.class_num = num_classes
        self.first_layer = nn.Sequential(
            nn.Conv2d(1, 32, (3, 6), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, (3, 6), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((1, 3)),
            nn.Dropout(0.1),
            nn.Conv2d(32, 64, (3, 6), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, (3, 6), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout(0.1),
        )
        self.features = nn.Sequential(
            nn.Conv1d(32, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Dropout(0.3),
            nn.Conv1d(128, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(3),
            nn.Dropout(0.3),
            nn.Conv1d(256, 512, 3, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, num_classes, 3, padding=1),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self._initialize_weights()

    def forward(self, x):
        x = self.first_layer(x)          # [B, 64, 1, 296]
        x = x.view(x.size(0), 32, -1)    # [B, 32, 592]
        x = self.features(x)             # [B, C, 65]
        return self.gap(x).squeeze(-1)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()
