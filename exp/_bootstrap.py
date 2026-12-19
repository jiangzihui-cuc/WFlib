"""Make ``import wflib`` work when running scripts from the repo root.

Upstream relies on ``pip install .``; the reproduction must also run without
installation, so every entry script imports this first.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
