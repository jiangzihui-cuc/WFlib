"""Paired, closed-set classroom benchmark. Generates all inputs in memory."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from exp.make_synthetic import gen_monitored
from wflib_pro.features import extract_taf
from wflib_pro.losses import CombinedLoss
from wflib_pro.metrics import anytime_policy, classification_metrics
from wflib_pro.models import build_model
from wflib_pro.modules import infer_mask

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K, BATCH, EPOCHS = 6, 40, 10
PS = list(range(20, 101, 10))
VARIANTS = ["HolmesBase", "HolmesPro", "NoAttention", "NoMask", "LinearHead",
            "DFBase", "DFPro"]


class Mean(nn.Module):
    def forward(self, x, mask):
        weights = mask.transpose(1, 2)
        return (x * weights).sum(1) / weights.sum(1).clamp_min(1)


class Linear(nn.Linear):
    def forward(self, x, labels=None):
        return super().forward(x)


def samples():
    rng = np.random.RandomState(2024)
    seen = set()

    def split(n):
        y = np.repeat(np.arange(K, dtype=np.int64), n)
        x = np.stack([gen_monitored(rng, int(c), 5000) for c in y])
        for row in x:
            assert row.tobytes() not in seen
            seen.add(row.tobytes())
        return x, torch.tensor(y, device=DEVICE)

    def encode(x, y, p=100):
        cutoff = np.abs(x).max(1, keepdims=True).astype(float) * p / 100
        prefix = np.where(np.abs(x) <= cutoff, x, 0)
        if p == 100:
            assert np.array_equal(prefix, x)
        taf = np.stack([extract_taf(row) for row in prefix])
        return (torch.tensor(taf, device=DEVICE),
                torch.tensor(np.sign(prefix[:, None]), device=DEVICE), y)

    train, valid, test = split(100), split(20), split(40)
    return encode(*train), encode(*valid), [encode(*test, p) for p in PS]


def trial(name, seed, train, valid, tests):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    df = name.startswith("DF")
    model = build_model(name if name in ("HolmesBase", "DFBase", "DFPro") else "HolmesPro", K)
    if name == "NoAttention":
        model.pool = Mean()
    if name == "LinearHead":
        model.head = Linear(128, K)
    model.to(DEVICE)
    embed = model.task == "embed"
    loss_fn = CombinedLoss(aux_weight=1 if embed else (0 if df else 0.5))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002 if df else 0.0005, weight_decay=1e-4)
    torch.manual_seed(seed)

    def inputs(split):
        x = split[int(df)]
        mask = infer_mask(x)
        if name == "NoMask":
            mask.fill_(1)
        return x, mask, split[2]

    x, m, y = inputs(train)
    vx, vm, vy = inputs(valid)

    def forward(a, b, centers):
        out = model(a, b)
        if embed:
            return 10 * F.normalize(out) @ centers.T
        return out

    def predict(a, b, centers=None):
        return torch.cat([forward(u, v, centers)
                          for u, v in zip(a.split(BATCH), b.split(BATCH))])

    def sync():
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    best, history = -1, []
    sync()
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        for ids in np.split(rng.permutation(len(y)), len(y) // BATCH):
            i = torch.tensor(ids, device=DEVICE)
            opt.zero_grad(set_to_none=True)
            logits, features = model(x[i], m[i], labels=y[i], return_emb=True)
            loss = loss_fn(logits, features, y[i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            centers = None
            if embed:
                z = torch.cat([model(a, b) for a, b in zip(x.split(BATCH), m.split(BATCH))])
                centers = F.normalize(torch.stack([z[y == c].mean(0) for c in range(K)]))
            score = (predict(vx, vm, centers).argmax(1) == vy).float().mean().item()
            history.append(score)
            if score > best:
                best, state, saved = score, copy.deepcopy(model.state_dict()), centers
    sync()
    seconds = time.perf_counter() - start
    model.load_state_dict(state)
    with torch.no_grad():
        probs, curve = [], []
        for split in tests:
            tx, tm, ty = inputs(split)
            prob = predict(tx, tm, saved).softmax(1).cpu().numpy()
            assert np.isfinite(prob).all()
            probs.append(prob)
            labels = ty.cpu().numpy()
            metrics = classification_metrics(labels, prob.argmax(1), K)
            curve.append([metrics["accuracy"], metrics["f1_macro"]])
        times = []
        for _ in range(11):
            sync()
            t = time.perf_counter()
            predict(tx, tm, saved)
            sync()
            times.append((time.perf_counter() - t) * 1000 / len(ty))
    return dict(name=name, seed=seed, params=sum(p.numel() for p in model.parameters()),
                valid=history, epoch=history.index(best)+1, train_s=seconds,
                ms=float(np.median(times[1:])), curve=curve,
                policy=anytime_policy(probs, labels, PS))


if __name__ == "__main__":
    torch.set_num_threads(6)
    result = dict(torch=torch.__version__, numpy=np.__version__, ps=PS,
                  device=torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu", rows=[])
    print(result, flush=True)
    data = samples()
    for seed in (2024, 2025, 2026):
        for name in VARIANTS:
            row = trial(name, seed, *data)
            print(seed, name, row["curve"][-1], row["train_s"], flush=True)
            result["rows"].append(row)
            Path("synthetic_results.json").write_text(json.dumps(result, indent=2), encoding="utf8")
