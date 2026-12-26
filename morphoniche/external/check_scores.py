"""Reconstruct all predictions with direct Ridge solves and check locked scores."""

import json

import numpy as np
from scipy.stats import spearmanr

from morphoniche.external.niches import STORE, lock
from morphoniche.external.score import DEST, OUT, SEEDS, load, panels, read, save


def direct(train, external, y, model):
    sd = train.std(0)
    keep = sd > 1e-10
    x = (
        (np.vstack((train, external))[:, keep] - train[:, keep].mean(0)) / sd[keep]
    ) / np.sqrt(keep.sum())
    if model["family"] != "linear":
        rng = np.random.default_rng(409)
        kernel = np.cos(
            x @ rng.standard_normal((x.shape[1], 128)) + rng.uniform(0, 2 * np.pi, 128)
        )
        x = np.c_[x, kernel / 8] / np.sqrt(2)
    x -= x[: len(y)].mean(0)
    a = x[: len(y)]
    b = np.linalg.solve(
        a.T @ a + model["alpha"] * np.eye(a.shape[1]), a.T @ ((y - y.mean()) / y.std())
    )
    return x[len(y) :] @ b


def check():
    assert lock() == json.loads((OUT / "phase6_training.json").read_text())["lock"]
    _, _, src, _, targets, y = load()
    spec = json.loads((OUT / "phase6_source.json").read_text())
    info = read("phase6_metrics.csv")
    means = []
    with np.load(DEST / "predictions.npz") as z:
        p = z["patient"]
        sections = read("phase6_sections.csv")
        assert len(np.unique(p)) == len(sections) == 13
        for r in sections:
            with np.load(STORE / (r["section"] + ".npz")) as a:
                means.append(a["counts"] / a["sizes"][:, None])
        means = np.vstack(means)
        raw = np.log(1 + means[:, targets].sum(1))
        np.testing.assert_allclose((raw - y.mean()) / y.std(), z["truth"], atol=1e-12)
        a = z["image_scores"]
        image = a.mean(0)
        var = ((a - image) ** 2).sum(0) / 2
        w = 0.1 * spec["spread"] ** 2 / (spec["spread"] ** 2 + var)
        results = []
        for model in spec["models"]:
            panel = model["panel"]
            ids = panels(targets, panel)[75]
            g = direct(np.log1p(src[:, ids]), np.log1p(means[:, ids]), y, model)
            np.testing.assert_allclose(g, z[f"gene_{panel}"], atol=1e-10)
            for r in info:
                if int(r["panel"]) != panel:
                    continue
                group = p == r["patient"]
                pred = {
                    "genes": g,
                    "image": image,
                    "fixed": 0.9 * g + 0.1 * image,
                    "half": 0.95 * g + 0.05 * image,
                    "uncertainty": (1 - w) * g + w * image,
                }[r["method"]]
                err = pred[group] - z["truth"][group]
                rho = spearmanr(
                    np.round(pred[group], 12), np.round(z["truth"][group], 12)
                ).statistic
                np.testing.assert_allclose(
                    [abs(err).mean(), err.mean(), rho],
                    [float(r[col]) for col in ("mae", "bias", "rho")],
                    atol=2e-6,
                )
                results.append(r)
        assert len(results) == len(info) == 195
        diagnostics = []
        for r in sections:
            group = p == r["patient"]
            d = {
                "patient": r["patient"],
                "section": r["section"],
                "observed_mean": raw[group].mean(),
            }
            for name, pred in [
                ("gene", np.stack([z[f"gene_{s}"] for s in SEEDS])),
                ("image", image[None, :]),
                (
                    "fixed",
                    np.stack([0.9 * z[f"gene_{s}"] + 0.1 * image for s in SEEDS]),
                ),
            ]:
                error = pred[:, group] - z["truth"][group]
                d[name + "_mean"] = pred[:, group].mean() * y.std() + y.mean()
                d[name + "_over"] = np.maximum(error, 0).mean()
                d[name + "_under"] = np.maximum(-error, 0).mean()
            diagnostics.append(d)
        save("phase6_diagnostics.csv", diagnostics)
        print("Recomputed all 195 rows", len(raw), "patches")
        for key in list(diagnostics[0])[2:]:
            print(key, np.mean([r[key] for r in diagnostics]))


if __name__ == "__main__":
    check()
