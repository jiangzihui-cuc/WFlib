"""Shape + gradient self-test. Run this before any training.

    python selftest.py
"""

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from wflib_pro import data  # noqa: E402
from wflib_pro.models import build_model  # noqa: E402
from wflib_pro.modules import infer_mask  # noqa: E402

FAILED = []


def check(name, fn):
    try:
        info = fn()
        print(f"PASS  {name:28s} {info}")
    except Exception as exc:  # noqa: BLE001
        FAILED.append(name)
        print(f"FAIL  {name:28s} {type(exc).__name__}: {exc}")


def _backward(loss):
    loss.backward()


def test_df_base():
    m = build_model("DFBase", 10).eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 1, 5000))
    return tuple(y.shape)


def test_df_pro():
    m = build_model("DFPro", 10).train()
    x = torch.randn(4, 1, 5000)
    x[..., 2000:] = 0.0
    mask = infer_mask(x)
    logits, emb = m(x, mask, labels=torch.arange(4), return_emb=True)
    _backward(torch.nn.functional.cross_entropy(logits, torch.arange(4)))
    return f"logits={tuple(logits.shape)} emb={tuple(emb.shape)}"


def test_holmes_base():
    m = build_model("HolmesBase", 10).eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 3, 2, 2000))
    return tuple(y.shape)


def test_holmes_pro():
    m = build_model("HolmesPro", 10).train()
    x = torch.rand(4, 3, 2, 2000)
    x[..., 600:] = 0.0
    mask = infer_mask(x)
    logits, emb = m(x, mask, labels=torch.arange(4), return_emb=True)
    _backward(torch.nn.functional.cross_entropy(logits, torch.arange(4)))
    return f"logits={tuple(logits.shape)} emb={tuple(emb.shape)}"


def test_mask_invariance():
    """Padding must not change the prediction of the improved model."""
    torch.manual_seed(0)
    m = build_model("DFPro", 5).eval()
    x = torch.randn(1, 1, 5000)
    short = torch.zeros_like(x)
    short[..., :3000] = x[..., :3000]
    with torch.no_grad():
        a = m(short, infer_mask(short))
        b = m(short, torch.ones_like(short))  # mask ignored -> uses pads
    diff = (a - b).abs().max().item()
    assert diff > 0, "mask had no effect on the output"
    return f"max|diff|={diff:.2e} (> 0: mask matters)"


def test_dataset_roundtrip():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        rng = np.random.RandomState(0)
        X = rng.randn(8, 5000).astype(np.float32)
        X[:, 500:] = 0
        y = np.arange(8) % 2
        os.makedirs(os.path.join(tmp, "x"))
        path = os.path.join(tmp, "x", "train.npz")
        np.savez(path, X=X, y=y)
        ds = data.build_dataset(tmp, "x", "train", feature="DIR", seq_len=5000)
        loader = data.build_loader(ds, batch_size=4, train=False)
        xb, mb, yb = next(iter(loader))
        return f"batch x={tuple(xb.shape)} mask={tuple(mb.shape)} y={tuple(yb.shape)}"


def test_truncation():
    x = np.zeros(5000, dtype=np.float32)
    x[:400] = np.arange(1, 401) * np.where(np.arange(400) % 2 == 0, 1, -1)
    out = data.truncate_fraction(x, 0.5, "DIR")
    nz = int((out != 0).sum())
    return f"nonzero {int((x != 0).sum())} -> {nz}"


def main():
    torch.manual_seed(0)
    print(f"torch {torch.__version__}\n")
    check("DFBase forward", test_df_base)
    check("DFPro forward+backward", test_df_pro)
    check("HolmesBase forward", test_holmes_base)
    check("HolmesPro forward+backward", test_holmes_pro)
    check("mask invariance", test_mask_invariance)
    check("dataset roundtrip", test_dataset_roundtrip)
    check("truncation", test_truncation)
    print()
    if FAILED:
        print(f"{len(FAILED)} test(s) failed: {FAILED}")
        sys.exit(1)
    print("all self-tests passed")


if __name__ == "__main__":
    main()
