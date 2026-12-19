"""Compare the local baselines to the pinned reproduction with identical weights."""
import importlib.util
import subprocess
import tempfile
from pathlib import Path

import torch

from wflib_pro.models import build_model

REV = "0a393e5e6840dc9327dd55c0540a54e621534053"


@torch.no_grad()
def check(name, shape):
    source = subprocess.check_output(["git", "show", f"{REV}:wflib/models/{name}.py"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("reproduction", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original = getattr(module, name)(6).eval()
    current = build_model(name + "Base", 6).eval()
    weights = original.state_dict()
    keys = current.state_dict()
    assert len(weights) == len(keys)
    for a, b in zip(weights, keys):
        assert a.split(".")[-1] == b.split(".")[-1]
        assert weights[a].shape == keys[b].shape
    current.load_state_dict(dict(zip(keys, weights.values())))
    x = torch.randn(*shape)
    x[0].zero_()
    x[1, ..., shape[-1] // 3:] = 0
    a, b = original(x), current(x)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    print(name, "state tensors:", len(keys), "max abs error:", (a-b).abs().max().item())


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(2024)
    check("DF", (4, 1, 5000))
    check("Holmes", (4, 3, 2, 2000))
