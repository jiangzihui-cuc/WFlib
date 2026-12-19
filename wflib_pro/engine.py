"""Training / inference engine (AMP, EMA, warmup+cosine, early stop, metadata)."""

import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .losses import CombinedLoss
from .metrics import classification_metrics
from .models.holmes import compute_centroids
from .modules import ModelEMA, warmup_cosine


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    optimizer: str = "AdamW"
    scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    clip: float = 1.0
    label_smoothing: float = 0.0
    aux_weight: float = 0.0
    trunc_prob: float = 0.0
    trunc_low: float = 0.2
    trunc_high: float = 1.0
    amp: bool = False
    ema: float = 0.0
    early_stop: int = 10
    grad_accum: int = 1
    workers: int = 0
    device: str = "cpu"
    seed: int = 2024
    metric: str = "accuracy"
    log_every: int = 1


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def embed_loader(model, loader, device):
    model.eval()
    embs, labels = [], []
    for x, mask, y in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        out = model(x, mask)
        emb = out[1] if isinstance(out, tuple) else out
        embs.append(emb.float().cpu())
        labels.append(y)
    return torch.cat(embs), torch.cat(labels)


@torch.no_grad()
def predict(model, loader, device, num_classes, centroids=None, tta=0):
    """Return (y_true, y_pred, score, probs).

    ``score`` is the monitoredness score used for open-world detection:
    max softmax for classifiers, max cosine similarity for embedding models.
    """
    model.eval()
    y_true, preds, scores, prob_list, logit_list = [], [], [], [], []
    for x, mask, y in loader:
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        logits = model(x, mask)
        if tta > 0:
            for shift in range(1, tta + 1):
                for sign in (-1, 1):
                    logits = logits + model(shift_tensor(x, sign * shift), shift_tensor(mask, sign * shift))
            logits = logits / (1 + 2 * tta)
        if model.task == "classify":
            logit_list.append(logits.float().cpu())
            probs = F.softmax(logits.float(), dim=1)
            score, pred = probs.max(dim=1)
        else:
            assert centroids is not None, "embedding models need centroids"
            sim = F.normalize(logits.float(), dim=1) @ F.normalize(centroids.to(device), dim=1).t()
            score, pred = sim.max(dim=1)
            probs = F.softmax(sim * 10.0, dim=1)
        prob_list.append(probs.cpu())
        preds.append(pred.cpu())
        scores.append(score.cpu())
        y_true.append(y)
    return {
        "y_true": torch.cat(y_true).numpy(),
        "y_pred": torch.cat(preds).numpy(),
        "score": torch.cat(scores).numpy(),
        "probs": torch.cat(prob_list).numpy(),
        "logits": torch.cat(logit_list).numpy() if logit_list else None,
    }


def shift_tensor(x, shift):
    """Shift along the time axis with zero fill (used for TTA)."""
    if shift == 0:
        return x
    out = torch.zeros_like(x)
    if shift > 0:
        out[..., shift:] = x[..., :-shift]
    else:
        out[..., :shift] = x[..., -shift:]
    return out


def evaluate(model, valid_loader, device, num_classes, train_loader=None):
    if model.task == "classify":
        res = predict(model, valid_loader, device, num_classes)
        m = classification_metrics(res["y_true"], res["y_pred"], num_classes)
        return {"accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}
    # embedding model: nearest centroid (same protocol as the Holmes evaluation)
    train_emb, train_y = embed_loader(model, train_loader, device)
    centroids = compute_centroids(train_emb, train_y, num_classes)
    res = predict(model, valid_loader, device, num_classes, centroids=centroids)
    m = classification_metrics(res["y_true"], res["y_pred"], num_classes)
    return {"accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}


def train_one_epoch(model, loader, optimizer, criterion, cfg, device, epoch, scheduler=None, ema=None):
    model.train()
    total_loss, total_n = 0.0, 0
    params = [p for p in model.parameters() if p.requires_grad]
    use_amp = cfg.amp and device.type in ("cpu", "cuda")
    optimizer.zero_grad(set_to_none=True)
    for step, (x, mask, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, emb = model(x, mask, labels=y, return_emb=True)
            loss = criterion(logits, emb, y)
        (loss / cfg.grad_accum).backward()
        if (step + 1) % cfg.grad_accum == 0:
            if cfg.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)
        total_loss += float(loss.detach()) * cfg.grad_accum * x.size(0)
        total_n += x.size(0)
    return total_loss / max(1, total_n)


def fit(model, train_loader, valid_loader, cfg, num_classes, meta, out_path):
    device = torch.device(cfg.device)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = getattr(torch.optim, cfg.optimizer)(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    scheduler = warmup_cosine(optimizer, total_steps, cfg.warmup_ratio) if cfg.scheduler == "cosine" else None
    criterion = CombinedLoss(
        aux_weight=1.0 if model.task == "embed" else cfg.aux_weight,
        label_smoothing=cfg.label_smoothing,
    )
    ema = ModelEMA(model, cfg.ema) if cfg.ema > 0 else None

    history, best, best_epoch, bad = [], -1.0, -1, 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, cfg, device, epoch, scheduler, ema)
        metrics = evaluate(model, valid_loader, device, num_classes, train_loader)
        metrics["train_loss"] = round(loss, 4)
        metrics["lr"] = round(optimizer.param_groups[0]["lr"], 6)
        metrics["epoch"] = epoch
        metrics["time_s"] = round(time.time() - t0, 1)
        history.append(metrics)
        print(f"[{epoch:03d}] loss={loss:.4f} acc={metrics['accuracy']:.4f} "
              f"f1={metrics['f1_macro']:.4f} lr={metrics['lr']:.2e} ({metrics['time_s']}s)", flush=True)

        score = metrics[cfg.metric]
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            save_checkpoint(out_path, model, meta, epoch, metrics)
        else:
            bad += 1
            if cfg.early_stop > 0 and bad >= cfg.early_stop:
                print(f"early stop at epoch {epoch} (best {cfg.metric}={best:.4f} @ {best_epoch})")
                break

    if ema is not None:
        ema.apply(model)
        metrics = evaluate(model, valid_loader, device, num_classes, train_loader)
        print(f"[ema] acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f}")
        if metrics[cfg.metric] > best:
            save_checkpoint(out_path, model, {**meta, "ema": True}, cfg.epochs, metrics)
            best = metrics[cfg.metric]
            best_epoch = cfg.epochs
        ema.restore(model)

    log = {"config": asdict(cfg), "history": history, "best": best, "best_epoch": best_epoch,
           "total_time_s": round(time.time() - t0, 1), "meta": meta}
    log_path = os.path.splitext(out_path)[0] + ".json"
    with open(log_path, "w") as fp:
        json.dump(log, fp, indent=2)
    print(f"saved {out_path} and {log_path}")
    print("=" * 64)
    print(f"TRAIN DONE  model={meta.get('model')}  epochs={len(history)}  "
          f"best {cfg.metric}={best:.4f} @ epoch {best_epoch}")
    print(f"checkpoint: {out_path}")
    print("=" * 64)
    return log


def save_checkpoint(path, model, meta, epoch, metrics):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta, "epoch": epoch, "metrics": metrics}, path)


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt
    # raw state_dict (e.g. from the original library)
    return {"model": ckpt, "meta": {}, "epoch": -1, "metrics": {}}
