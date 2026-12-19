"""Feature attribution used by the Holmes pipeline.

Upstream uses Captum's ``DeepLiftShap`` / ``GradientShap``. Captum is not
available offline here, so an Integrated-Gradients implementation with the same
input/output contract is used instead.
"""

import numpy as np
import torch


def _integrated_gradients(model, inputs, target, steps=16):
    baseline = torch.zeros_like(inputs)
    total = torch.zeros_like(inputs)
    for alpha in torch.linspace(0, 1, steps):
        x = (baseline + alpha * (inputs - baseline)).requires_grad_(True)
        out = model(x)
        score = out[:, target].sum() if out.dim() == 2 else out.sum()
        grad = torch.autograd.grad(score, x)[0]
        total = total + grad
    return (inputs - baseline) * total / steps


def feature_attr(model, attr_method, X, y, num_classes):
    """Return (num_classes, T) attribution curves for time features."""
    model.eval()
    attr_values = []
    for web in range(num_classes):
        bg_test_X = X[y == web]
        assert bg_test_X.shape[0] >= 12, f"class {web} has fewer than 12 samples"
        test_traffic = bg_test_X[2:12]
        attrs = _integrated_gradients(model, test_traffic, web)
        attr_result = attrs.detach().numpy().squeeze()
        # same reduction as upstream: (n_samples, C, T) -> (T,)
        attr_result = attr_result.sum(axis=0).sum(axis=0)
        attr_values.append(attr_result)
    return np.array(attr_values)
