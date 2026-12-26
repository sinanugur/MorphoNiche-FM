"""Image weights used in development and external evaluation."""

import numpy as np


def weights(g, u, spread, scale):
    w = 0.10 / (1 + (spread / scale) ** 2)
    return {
        "genes": np.zeros_like(g),
        "image": np.ones_like(g),
        "fixed": np.full_like(g, 0.1),
        "half": np.full_like(g, 0.05),
        "uncertainty": w,
        "matched": np.full_like(g, w.mean()),
        "uncertainty_disagreement": w / (1 + (g - u) ** 2),
    }
