"""Small nested, patient-grouped benchmark of gene predictors and frozen UNI late fusion."""

import csv
import itertools
import json

import numpy as np

from morphoniche.cameo.audit import OUT, SAMPLES
from morphoniche.cameo.order import SOURCE, verified_names
from morphoniche.cameo.sample import CACHE, PER_SLIDE
from morphoniche.panels import (
    HIDDEN,
    MARKERS,
    SEEDS,
    panels,
    ranks,
    shuffle_within_slides,
)

ALPHAS = (0.1, 1.0, 10.0, 100.0)
WEIGHTS = np.arange(0, 1.01, 0.1)
PERMUTATIONS = 32
PATIENTS = ("P1", "P2", "P3", "P4")


def load():
    names = verified_names()
    targets = [names.index(m) for m in MARKERS]
    with np.load(CACHE) as d:
        if names != d["genes"].tolist():
            raise ValueError("Stale panel in feature cache")
        patient, slide = d["patient"], d["slide"]
        for name, info in SAMPLES.items():
            group = slide == name.split("_")[0]
            if group.sum() != PER_SLIDE or not np.all(
                patient[group] == info["patient"]
            ):
                raise ValueError("Incorrect patient assignment")
        with (OUT / "phase2_sample.csv").open() as f:
            records = list(csv.DictReader(f))
        if (
            len({(r["shard"], r["row"]) for r in records}) != PER_SLIDE * len(SOURCE)
            or [r["patient"] for r in records] != patient.tolist()
            or [r["slide"] for r in records] != slide.tolist()
        ):
            raise ValueError("Check sample manifest")
        means = d["counts"] / d["sizes"][:, None]
        y = np.log1p(means[:, targets].sum(1))
        return patient, slide, means, d["uni"].astype(float), targets, y


def split_indices(patient):
    for n in (2, 3):
        for train in itertools.combinations(PATIENTS, n):
            yield train, np.isin(patient, train)


def transform(x, train):
    ref = x[train]
    sd = ref.std(0)
    active = sd > 1e-10
    if not active.any():
        raise ValueError("No varying features")
    z = (x[:, active] - ref.mean(0)[active]) / sd[active]
    return z / np.sqrt(z.shape[1])


def path(features, y, train):
    """Ridge path with an unpenalized intercept. Return held-out scores in train SDs."""
    mu, sd = y[train].mean(), y[train].std()
    if sd == 0:
        raise ValueError("Constant training target")
    z = (y[train] - mu) / sd
    x = features[train]
    mean = x.mean(0)
    x -= mean
    eigen, v = np.linalg.eigh(x.T @ x)
    weights = v @ ((v.T @ (x.T @ z))[:, None] / (eigen[:, None] + np.array(ALPHAS)))
    return (features[~train] - mean) @ weights


def fit_paths(x, y, patient, nonlinear=False):
    # The same two-patient fit supplies out-of-sample predictions for either remaining patient.
    predictions = {}
    for train, idx in split_indices(patient):
        features = transform(x, idx)
        pred = path(features, y, idx)
        if nonlinear:
            # Random Fourier approximation to a Gaussian kernel, mixed with the linear one.
            rng = np.random.default_rng(409)
            rff = np.cos(
                features @ rng.normal(size=(features.shape[1], 128))
                + rng.uniform(0, 2 * np.pi, 128)
            ) * np.sqrt(2 / 128)
            mixed = np.column_stack((features, rff)) / np.sqrt(2)
            pred = np.column_stack((pred, path(mixed, y, idx)))
        z = (y[~idx] - y[idx].mean()) / y[idx].std()
        for p in set(PATIENTS) - set(train):
            sel = patient[~idx] == p
            predictions[train, p] = (z[sel], pred[sel])
    return predictions


def choose(val):
    # Average validation losses by patient, including when validation sets differ in size.
    gene_loss = np.mean([np.abs(g - y[:, None]).mean(0) for y, g, u in val], axis=0)
    linear = int(gene_loss[: len(ALPHAS)].argmin())
    nonlinear = int(gene_loss[len(ALPHAS) :].argmin() + len(ALPHAS))
    gene = int(gene_loss.argmin())
    uni = int(
        np.mean([np.abs(u - y[:, None]).mean(0) for y, g, u in val], axis=0).argmin()
    )
    losses = [
        np.abs(
            g[:, gene, None] * (1 - WEIGHTS) + u[:, uni, None] * WEIGHTS - y[:, None]
        ).mean(0)
        for y, g, u in val
    ]
    return (
        linear,
        nonlinear,
        gene,
        uni,
        float(WEIGHTS[np.mean(losses, axis=0).argmin()]),
    )


def validation(genes, images, test):
    train = tuple(p for p in PATIENTS if p != test)
    val = []
    for p in train:
        key = tuple(t for t in train if t != p), p
        y, g = genes[key]
        val.append((y, g, images[key][1]))
    return choose(val)


def metrics(y, pred):
    rho = (
        None
        if np.ptp(pred) == 0 or np.ptp(y) == 0
        else float(np.corrcoef(ranks(y), ranks(pred))[0, 1])
    )
    return float(np.abs(y - pred).mean()), rho


def benchmark():
    patient, slide, means, uni, targets, y = load()
    images = fit_paths(uni, y, patient)
    rows, control, masks = [], [], {}
    for seed in SEEDS:
        for hidden, ids in panels(targets, seed).items():
            if hidden == 0 and seed != SEEDS[0]:
                continue
            if not set(ids).isdisjoint(targets):
                raise ValueError("Target leakage")
            masks[f"{seed}_{hidden}"] = ids.tolist()
            genes = fit_paths(np.log1p(means[:, ids]), y, patient, nonlinear=True)
            for test in PATIENTS:
                lin, nl, gene, img, weight = validation(genes, images, test)
                key = tuple(p for p in PATIENTS if p != test), test
                actual, g = genes[key]
                u = images[key][1][:, img]
                chosen = g[:, gene]
                fused = (1 - weight) * chosen + weight * u
                info = {
                    "patient": test,
                    "n": len(actual),
                    "seed": seed,
                    "hidden": hidden,
                    "observed": len(ids),
                }
                outcomes = {
                    "ridge": g[:, lin],
                    "nonlinear": g[:, nl],
                    "genes": chosen,
                    "uni": u,
                    "fusion": fused,
                }
                # Hold training and blend fixed. Break only local test-patch correspondence.
                shuffles = []
                for rep in range(PERMUTATIONS):
                    perm = shuffle_within_slides(slide[patient == test], rep)
                    pred = (1 - weight) * chosen + weight * u[perm]
                    mae, rho = metrics(actual, pred)
                    shuffles.append((mae, rho))
                    control.append(dict(**info, rep=rep, mae=mae, spearman=rho))
                for model, pred in [*outcomes.items(), ("shuffled", None)]:
                    mae, rho = (
                        metrics(actual, pred)
                        if pred is not None
                        else np.mean(shuffles, axis=0)
                    )
                    rows.append(
                        dict(
                            **info,
                            model=model,
                            mae=mae,
                            spearman=rho,
                            ridge_alpha=ALPHAS[lin],
                            nonlinear_alpha=ALPHAS[nl - len(ALPHAS)],
                            gene_model="ridge" if gene == lin else "nonlinear",
                            uni_alpha=ALPHAS[img],
                            image_weight=weight,
                        )
                    )
    return rows, control, masks


def summarize(rows):
    out = []
    for hidden in HIDDEN:
        subset = [r for r in rows if r["hidden"] == hidden]
        for p in (*PATIENTS, "mean"):
            if p == "mean":
                folds = out[-4:]
                metrics_ = {
                    k: np.mean([f[k] for f in folds])
                    for k in folds[0]
                    if k not in ("patient", "hidden")
                }
            else:
                data = [r for r in subset if r["patient"] == p]
                metrics_ = {
                    f"{m}_{k}": np.mean([r[k] for r in data if r["model"] == m])
                    for m in (
                        "ridge",
                        "nonlinear",
                        "genes",
                        "uni",
                        "fusion",
                        "shuffled",
                    )
                    for k in ("mae", "spearman")
                }
                metrics_["gene_gain"] = metrics_["genes_mae"] - metrics_["fusion_mae"]
                metrics_["pairing_gain"] = (
                    metrics_["shuffled_mae"] - metrics_["fusion_mae"]
                )
                metrics_["weight"] = np.mean([r["image_weight"] for r in data])
            out.append(dict(hidden=hidden, patient=p, **metrics_))
            if p == "mean" or hidden == 75:
                print(
                    hidden,
                    p,
                    {
                        k: round(float(v), 5)
                        for k, v in metrics_.items()
                        if "spearman" not in k
                    },
                )
    return out


def save(filename, rows):
    with (OUT / filename).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    rows, control, masks = benchmark()
    save("phase2_metrics.csv", rows)
    save("phase2_permutations.csv", control)
    save("phase2_summary.csv", summarize(rows))
    (OUT / "phase2_panels.json").write_text(json.dumps(masks) + "\n")
