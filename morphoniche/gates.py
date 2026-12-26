"""Patient cross-fitting, training-only recalibration and score-level mixture gates."""

import numpy as np

from morphoniche.ridge import ALPHAS, PATIENTS, SEEDS, fit_paths, panels, split_indices

RANKS = (0, 4, 8, 16)
TRAIN_SEEDS = (3481, 7351, 9811)
SETTINGS = [(rank, seed) for seed in TRAIN_SEEDS for rank in RANKS]


def crossfit(predictions, patient, outer):
    """Last axis is sample. For each inner patient use the model excluding it and outer."""
    ref = next(iter(predictions.values()))
    out = np.full_like(ref, np.nan, dtype=float)
    for p in PATIENTS:
        fit = tuple(q for q in PATIENTS if q not in {p, outer})
        rows = patient == p
        out[..., rows] = predictions[fit][..., rows]
    if not np.isfinite(out).all():
        raise ValueError("Missing held-out predictions")
    return out


def gene_paths(patient, means, targets, y):
    result = {}
    for seed in SEEDS:
        ids = panels(targets, seed)[75]
        if set(ids) & set(targets):
            raise ValueError("Target leakage")
        paths = fit_paths(np.log1p(means[:, ids]), y, patient, nonlinear=True)
        scores = {}
        for key, train in split_indices(patient):
            scores[key] = np.full((2 * len(ALPHAS), len(patient)), np.nan)
            for p in set(PATIENTS) - set(key):
                scores[key][:, patient == p] = paths[key, p][1].T
        result[seed] = scores
    return result


def scaled_labels(patient, y, outer):
    """Use exactly the center and scale from each contributing training split."""
    z = np.empty_like(y)
    for p in PATIENTS:
        tr = (patient != outer) & (patient != p)
        z[patient == p] = (y[patient == p] - y[tr].mean()) / y[tr].std()
    return z


def balanced(groups):
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[ids])


def affine(u, y, w):
    """Fit weighted least squares with a small identity penalty in training SD units."""
    mu = u @ w
    target = y @ w
    centered = u - mu[:, None]
    a = ((centered * (y - target)) @ w + 0.03) / ((centered**2) @ w + 0.03)
    a = np.clip(a, 0.0, 2.0)
    b = target - a * mu
    return a, b


def anchor(g, u, slides):
    """Exploratory batch mode: retain local image deviations, match the observable gene mean."""
    out = u.copy()
    for s in np.unique(slides):
        select = slides == s
        out[:, select] += (g[:, select] - u[:, select]).mean(1, keepdims=True)
    return out


def gate_weights(theta, g, u):
    # All features use the two predictions only. No slide or patient labels.
    logits = (
        theta[:, 0, None]
        + theta[:, 1, None] * g
        + theta[:, 2, None] * u
        + theta[:, 3, None] * np.abs(g - u)
    )
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def fit_gate(g, u, y, w, device, constant=False):
    import torch

    """Independent full-batch logistic gates, vectorized over rank, seed and panel."""
    a, b, t, weight = [
        torch.as_tensor(x, device=device, dtype=torch.float32) for x in (g, u, y, w)
    ]
    ones = torch.ones_like(a)
    design = torch.stack((ones, a, b, (a - b).abs()), dim=-1)
    if constant:
        design[:, :, 1:] = 0
    initial = a.new_tensor([-np.log(9.0), 0.0, 0.0, 0.0]).repeat(len(a), 1)
    theta = initial.clone().requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=0.045)
    for _ in range(150):
        optimizer.zero_grad(set_to_none=True)
        alpha = torch.sigmoid((theta[:, None, :] * design).sum(-1))
        residual = a + alpha * (b - a) - t
        # Smooth MAE and mild shrinkage toward the Phase 3 fixed 10% policy.
        loss = ((residual.square() + 1e-4).sqrt() * weight).sum() + 0.002 * (
            theta - initial
        ).square().sum()
        loss.backward()
        optimizer.step()
    out = theta.detach().cpu().numpy().astype(float)
    if not np.isfinite(out).all():
        raise ValueError("Gate diverged")
    return out


def fuse(patient, slides, y, outer, genes, images, device):
    z = scaled_labels(patient, y, outer)
    tr = patient != outer
    w = balanced(patient[tr])
    image = crossfit(images, patient, outer)
    meta = []
    gene = []
    for panel in SEEDS:
        candidates = crossfit(genes[panel], patient, outer)
        index = int(np.argmin(np.abs(candidates[:, tr] - z[tr]) @ w))
        for rank, seed in SETTINGS:
            gene.append(candidates[index])
            meta.append(
                {
                    "patient": outer,
                    "panel": panel,
                    "rank": rank,
                    "seed": seed,
                    "gene_index": index,
                }
            )
    g = np.stack(gene)
    u = np.tile(image, (len(SEEDS), 1))
    a, b = affine(u[:, tr], z[tr], w)
    calibrated = a[:, None] * u + b[:, None]
    aligned = anchor(g, u, slides)
    for i, r in enumerate(meta):
        r.update(slope=a[i], intercept=b[i])
    # Fit on inner out-of-patient scores; outer outcomes enter evaluation only.
    params = {}
    for method, inputs in [
        ("global", u),
        ("gate", u),
        ("cal_gate", calibrated),
        ("anchor_gate", aligned),
    ]:
        params[method] = fit_gate(
            g[:, tr], inputs[:, tr], z[tr], w, device, constant=method == "global"
        )
    return meta, params, g[:, ~tr], u[:, ~tr], z[~tr]


def predict(meta, params, g, u, slides):
    a = np.array([r["slope"] for r in meta])[:, None]
    b = np.array([r["intercept"] for r in meta])[:, None]
    calibrated = a * u + b
    aligned = anchor(g, u, slides)
    one = np.ones_like(g)
    yield "genes", g, one * 0
    yield "image", u, one
    yield "cal_image", calibrated, one
    for method, source in [
        ("fixed", u),
        ("global", u),
        ("gate", u),
        ("cal_fixed", calibrated),
        ("cal_gate", calibrated),
        ("anchor_fixed", aligned),
        ("anchor_gate", aligned),
    ]:
        weight = (
            gate_weights(params[method], g, source) if method in params else 0.10 * one
        )
        yield method, g + weight * (source - g), weight
