"""Stand-ins for ``pytorch_metric_learning`` used by upstream model_utils.

API-compatible with the two call sites:
    criterion(embeddings, labels, miner_output)   # triplet
    criterion(embeddings, labels)                 # supcon
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pairwise_distances(x):
    # x: [N, D] -> [N, N] euclidean distances
    return torch.cdist(x, x, p=2)


class TripletMarginMiner:
    """Semihard triplet miner (same selection rule pML uses)."""

    def __init__(self, margin=0.1, type_of_triplets="semihard"):
        self.margin = margin
        self.type_of_triplets = type_of_triplets

    def __call__(self, embeddings, labels):
        dist = _pairwise_distances(embeddings.detach())
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        diff = ~same
        eye = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
        pos = same & ~eye
        anchors, positives, negatives = [], [], []
        for i in range(len(labels)):
            pos_idx = torch.nonzero(pos[i], as_tuple=False).flatten()
            neg_idx = torch.nonzero(diff[i], as_tuple=False).flatten()
            if len(pos_idx) == 0 or len(neg_idx) == 0:
                continue
            a = dist[i]
            for p in pos_idx:
                d_ap = a[p]
                # semihard: negative further than positive but within margin
                mask = (dist[p][neg_idx] > d_ap) & (dist[p][neg_idx] < d_ap + self.margin)
                cand = neg_idx[mask]
                if len(cand) > 0:
                    anchors.append(i)
                    positives.append(int(p))
                    negatives.append(int(cand[0]))
                    break
        if not anchors:
            empty = torch.tensor([], dtype=torch.long, device=labels.device)
            return empty, empty, empty
        return (
            torch.tensor(anchors, device=labels.device),
            torch.tensor(positives, device=labels.device),
            torch.tensor(negatives, device=labels.device),
        )


class TripletMarginLoss(nn.Module):
    def __init__(self, margin=0.1):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, labels, indices_tuple):
        a, p, n = indices_tuple
        if a.numel() == 0:
            return (embeddings * 0).sum()
        d_ap = torch.pairwise_distance(embeddings[a], embeddings[p])
        d_an = torch.pairwise_distance(embeddings[a], embeddings[n])
        return F.relu(d_ap - d_an + self.margin).mean()


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al.), temperature-scaled."""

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
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        pos_mask = pos_mask.masked_fill(eye, 0.0)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        if valid.sum() == 0:
            return (features * 0).sum()
        loss = -(pos_mask * log_prob).sum(dim=1)[valid] / pos_count[valid]
        return loss.mean()
