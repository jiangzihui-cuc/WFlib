"""Var-CNN (PETS'19): separate direction/time towers with dilated residual blocks."""

import torch
import torch.nn as nn


class DilatedBasic1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride, dilation1, dilation2):
        super(DilatedBasic1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=stride,
                               padding=dilation1, dilation=dilation1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, stride=1,
                               padding=dilation2, dilation=dilation2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm1d(out_channels),
            )
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.stem = nn.Sequential(
            nn.ConstantPad1d(3, 0),
            nn.Conv1d(1, 64, kernel_size=7, stride=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        channels = [64, 64, 128, 128, 256, 256, 512, 512]
        strides = [1, 1, 2, 1, 2, 1, 2, 1]
        dilations = [(1, 2), (4, 8), (1, 2), (4, 8), (1, 2), (4, 8), (1, 2), (4, 8)]
        blocks, in_c = [], 64
        for i in range(8):
            blocks.append(DilatedBasic1D(in_c, channels[i], strides[i], *dilations[i]))
            in_c = channels[i]
        self.blocks = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.gap(x).squeeze(-1)


class VarCNN(nn.Module):
    def __init__(self, num_classes):
        super(VarCNN, self).__init__()
        self.dir_encoder = Encoder()
        self.time_encoder = Encoder()
        self.classifier = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        dir_x, time_x = x[:, 0:1, :], x[:, 1:, :]
        return self.classifier(torch.cat([self.dir_encoder(dir_x), self.time_encoder(time_x)], dim=1))
