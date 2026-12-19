"""Triplet Fingerprinting (CCS'19): DF trunk + 64-d embedding, trained with triplet loss."""

import torch.nn as nn

from .DF import ConvBlock


class TF(nn.Module):
    def __init__(self, num_classes=None):
        super(TF, self).__init__()
        filter_num = [32, 64, 128, 256]
        self.feature_extraction = nn.Sequential(
            ConvBlock(1, filter_num[0], 8, 1, 8, 4, 0.1, nn.ELU),
            ConvBlock(filter_num[0], filter_num[1], 8, 1, 8, 4, 0.1, nn.ReLU),
            ConvBlock(filter_num[1], filter_num[2], 8, 1, 8, 4, 0.1, nn.ReLU),
            ConvBlock(filter_num[2], filter_num[3], 8, 1, 8, 4, 0.1, nn.ReLU),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(filter_num[3] * 18, 64))

    def forward(self, x):
        return self.classifier(self.feature_extraction(x))
