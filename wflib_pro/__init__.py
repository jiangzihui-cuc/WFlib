"""WFlib-Pro: an improved, mask-aware fork of the WFlib reproduction.

Highlights
----------
1. Mask-aware modelling: zero padding is never treated as traffic.
2. Online truncation curriculum instead of offline 3x augmentation.
3. End-to-end prototype (CosFace) head: learned class centroids + margins.
4. Anytime inference: stop as soon as the model is confident enough.
5. Calibration: temperature scaling + open-set threshold search.
6. Engineering: mmap datasets, AMP, EMA, warmup+cosine, early stop,
   checkpoints that carry their own metadata.
"""

__version__ = "0.2.0-pro"

from . import data, engine, losses, metrics, models, modules  # noqa: F401
