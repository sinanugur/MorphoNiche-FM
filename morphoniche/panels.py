"""Target exclusion, nested masks and within-slide controls."""

import numpy as np

from morphoniche.cameo.order import verified_names

MARKERS = ("CD3E", "CD3G", "TRAC")
SEEDS = (17, 29, 43)
PRIMARY = 75
HIDDEN = (0, 25, 50, PRIMARY)


def markers():
    names = verified_names()
    return [names.index(g) for g in MARKERS]


def panels(target, seed):
    eligible = np.setdiff1d(np.arange(280), target)
    order = np.random.default_rng(seed).permutation(eligible)
    return {h: np.sort(order[: round(len(order) * (100 - h) / 100)]) for h in HIDDEN}


def shuffle_within_slides(slides, seed):
    rng = np.random.default_rng(seed + 1000)
    idx = np.arange(len(slides))
    for slide in np.unique(slides):
        mask = slides == slide
        idx[mask] = rng.permutation(idx[mask])
    return idx


def kernel(features, train):
    # Linear Ridge in dual form. Divide each block by sqrt(width) before fusion.
    z = features - features[train].mean(0)
    scale = features[train].std(0)
    z[:, scale == 0] = 0
    z /= np.where(scale == 0, 1, scale)
    return (z @ z[train].T) / z.shape[1]


def predict(k, train, y):
    coef = np.linalg.solve(k[train] + np.eye(train.sum()), y[train])
    return k[~train] @ coef


def ranks(a):
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inv]
