"""Model registry with the input contract of every architecture."""

from .df import DFBaseline, DFPro
from .holmes import HolmesBaseline, HolmesPro

MODEL_REGISTRY = {
    "DFBase": DFBaseline,
    "DFPro": DFPro,
    "HolmesBase": HolmesBaseline,
    "HolmesPro": HolmesPro,
}

# feature + sequence length each model expects (checked by train/test)
MODEL_DEFAULTS = {
    "DFBase": {"feature": "DIR", "seq_len": 5000},
    "DFPro": {"feature": "DIR", "seq_len": 5000},
    "HolmesBase": {"feature": "TAF", "seq_len": 2000},
    "HolmesPro": {"feature": "TAF", "seq_len": 2000},
}

__all__ = ["DFBaseline", "DFPro", "HolmesBaseline", "HolmesPro",
           "MODEL_REGISTRY", "MODEL_DEFAULTS", "build_model"]


def build_model(name, num_classes, **kwargs):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes, **kwargs)
