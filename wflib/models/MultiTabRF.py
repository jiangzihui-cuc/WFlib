"""RF with a linear head instead of GAP (upstream exports it but ships no script)."""

import torch.nn as nn

from .RF import RF


class MultiTabRF(RF):
    def __init__(self, num_classes=100):
        super(MultiTabRF, self).__init__(num_classes=num_classes)
        self.mlp = nn.Sequential(nn.Flatten(), nn.Linear(num_classes * 65, num_classes))

    def forward(self, x, num_tabs=1):
        x = self.first_layer(x)
        x = x.view(x.size(0), 32, -1)
        x = self.features(x)
        return self.mlp(x)
