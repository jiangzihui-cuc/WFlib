"""AWF baseline: 3 conv blocks + FC, no BN, input dropout (seq_len must be 3000)."""

import torch.nn as nn


class AWF(nn.Module):
    def __init__(self, num_classes=100):
        super(AWF, self).__init__()
        self.features = nn.Sequential(
            nn.Dropout(0.25),
            nn.Conv1d(1, 32, kernel_size=5, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
        )
        self.classifier = nn.Linear(32 * 45, num_classes)

    def forward(self, x):
        assert x.shape[-1] == 3000, "AWF requires seq_len=3000"
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
