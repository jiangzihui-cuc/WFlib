"""Losses used by the improved models."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al. 2020)."""

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels, mask=None):
        device = features.device
        n = features.shape[0]
        features = F.normalize(features, dim=1)
        sim = features @ features.t() / self.temperature
        eye = torch.eye(n, dtype=torch.bool, device=device)
        sim = sim.masked_fill(eye, -1e9)
        pos = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().masked_fill(eye, 0.0)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        count = pos.sum(dim=1)
        valid = count > 0
        if valid.sum() == 0:
            return (features * 0).sum()
        loss = -(pos * log_prob).sum(dim=1)[valid] / count[valid]
        return loss.mean()


class CombinedLoss(nn.Module):
    """``CE(logits, y) + aux_weight * SupCon(emb, y)``; either term may be off."""

    def __init__(self, aux_weight=0.0, label_smoothing=0.0, temperature=0.1):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.aux_weight = aux_weight
        self.supcon = SupConLoss(temperature=temperature)

    def forward(self, logits, emb, targets):
        anchor = logits if logits is not None else emb
        loss = anchor.new_zeros(())
        if logits is not None:
            loss = loss + self.ce(logits, targets)
        if self.aux_weight > 0 and emb is not None:
            loss = loss + self.aux_weight * self.supcon(emb, targets)
        return loss
