"""Controlled calibration experiment. No dataset, model or network access."""

import numpy as np

from morphoniche.blend import weights


def simulate(offset=0.0, seed=203):
    """Change only the image intercept. Hold all predictions and noise fixed."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(6, 200))
    genes = truth + rng.normal(0, 0.45, truth.shape)
    image = truth + rng.normal(0, 0.60, truth.shape) + offset
    seeds = image + rng.normal(0, 0.12, (3, *truth.shape))
    mean, spread = seeds.mean(0), seeds.std(0, ddof=1)
    policies = weights(genes, mean, spread, scale=0.12)
    estimates = {}
    for name in ("genes", "fixed", "uncertainty"):
        w = policies[name]
        pred = (1 - w) * genes + w * mean
        errors = np.abs(pred - truth).mean(1)
        rank = lambda a: a.argsort().argsort()
        rho = [
            np.corrcoef(rank(x), rank(y))[0, 1]
            for x, y in zip(pred, truth, strict=True)
        ]
        estimates[name] = {"mae": float(errors.mean()), "rho": float(np.mean(rho))}
    return estimates


def main():
    print("Synthetic example | six groups, 200 fields each")
    print("Image offset    Method              MAE    Spearman")
    for offset in (0.0, 2.5):
        for method, r in simulate(offset).items():
            print(f"{offset:12.1f}    {method:14}  {r['mae']:7.4f}    {r['rho']:7.4f}")
