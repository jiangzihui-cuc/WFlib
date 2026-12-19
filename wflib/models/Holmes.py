"""Holmes (CCS'24). Transcribed verbatim from WFlib/models/Holmes.py.

Input [B, 3, 2, 2000] (TAF) -> 128-d embedding (no logits, no classifier).
"""

import math

import torch
import torch.nn as nn


class ConvBlock1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(ConvBlock1d, self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                      dilation=dilation, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
                      dilation=dilation, padding="same"),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)
        self.last_relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.last_relu(out + res)


class ConvBlock2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ConvBlock2d, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding="same"),
            nn.BatchNorm2d(out_channels, eps=1e-05, momentum=0.1, affine=True),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size,
                      stride=1, padding="same"),
            nn.BatchNorm2d(out_channels, eps=1e-05, momentum=0.1, affine=True),
            nn.ReLU(),
        )
        self.downsample = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)
        self.last_relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.last_relu(out + res)


class Encoder2d(nn.Module):
    def __init__(self, in_channels, out_channels, conv_num_layers):
        super(Encoder2d, self).__init__()
        layers = []
        cur_in_channels, cur_out_channels = in_channels, 32
        for i in range(conv_num_layers):
            layers.append(ConvBlock2d(cur_in_channels, cur_out_channels, (3, 7)))
            if i < conv_num_layers - 1:
                layers.append(nn.MaxPool2d((1, 3)))
            else:
                layers.append(nn.MaxPool2d((2, 2)))
            layers.append(nn.Dropout(0.1))
            cur_in_channels = cur_out_channels
            cur_out_channels = cur_out_channels * 2
            if i == conv_num_layers - 2:
                cur_out_channels = out_channels
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class Encoder1d(nn.Module):
    def __init__(self, in_channels, out_channels, conv_num_layers):
        super(Encoder1d, self).__init__()
        layers = []
        cur_in_channels, cur_out_channels = in_channels, 128
        for i in range(conv_num_layers):
            layers.append(ConvBlock1d(cur_in_channels, cur_out_channels, 3))
            if i < conv_num_layers - 1:
                layers.append(nn.MaxPool1d(3))
                layers.append(nn.Dropout(0.3))
            cur_in_channels = cur_out_channels
            cur_out_channels = cur_out_channels * 2
            if i == conv_num_layers - 2:
                cur_out_channels = out_channels
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class Holmes(nn.Module):
    def __init__(self, num_classes=None):
        super(Holmes, self).__init__()
        in_channels_1d = 16
        conv_num_layers_1d = 4
        out_channels_2d = 64
        conv_num_layers_2d = 2
        emb_size = 128

        self.in_channels_1d = in_channels_1d
        self.encoder2d = Encoder2d(in_channels=3, out_channels=out_channels_2d, conv_num_layers=conv_num_layers_2d)
        self.encoder1d = Encoder1d(in_channels=in_channels_1d, out_channels=emb_size, conv_num_layers=conv_num_layers_1d)
        self.classifier = nn.AdaptiveAvgPool1d(1)
        self._initialize_weights()

    def forward(self, x):
        x = self.encoder2d(x)
        x = x.view(x.shape[0], self.in_channels_1d, -1)
        x = self.encoder1d(x)
        x = self.classifier(x)
        return x.view(x.shape[0], -1)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()
