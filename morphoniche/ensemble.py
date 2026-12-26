"""Uncertainty-aware score fusion with train-only scales and matched controls."""

import hashlib
import json

import numpy as np

from morphoniche.blend import weights
from morphoniche.cameo.images import digest
from morphoniche.gates import balanced, crossfit, gene_paths, scaled_labels
from morphoniche.paths import OUT, ROOT
from morphoniche.ridge import (
    PATIENTS,
    SEEDS,
    load,
    metrics,
    save,
    shuffle_within_slides,
    split_indices,
)

TRAIN = (3481, 7351, 9811)
METHODS = (
    "genes",
    "image",
    "fixed",
    "half",
    "uncertainty",
    "matched",
    "uncertainty_disagreement",
)


def read_images(patient):
    folder = ROOT / "models" / "phase5"

    proof = json.loads((folder / "verified.json").read_text())
    assert proof["manifest"] == digest() and set(proof["exact_repeats"]) == set(
        PATIENTS
    ) | {"P3_P4"}
    records = {}
    for stage in ("baseline", "ensemble", "confirm"):
        log = json.loads((folder / f"{stage}.json").read_text())
        assert log["manifest"] == digest() and log["precision"] == "highest"
        assert log["attention"] == "eager" and log["deterministic"]
        for row in log["fits"]:
            key = row["excluded"], row["seed"]
            if stage == "confirm":
                assert row == records[key]
            else:
                assert key not in records
                records[key] = row
    assert len(records) == 30
    images = {}
    for key, mask in split_indices(patient):
        tag = "_".join(p for p in PATIENTS if p not in key)
        with np.load(folder / f"exclude_{tag}.npz") as f:
            assert str(f["manifest"]) == digest() and tuple(f["train"]) == key

            assert tuple(f["seeds"]) == TRAIN
            scores = f["scores"]
            for seed, pred in zip(TRAIN, scores, strict=True):
                assert (
                    hashlib.sha256(pred[~mask].astype(np.float32).tobytes()).hexdigest()
                    == records[tag, seed]["scores"]
                )
            assert scores.shape == (3, len(mask)) and np.isnan(scores[:, mask]).all()
            assert np.isfinite(scores[:, ~mask]).all()
            images[key] = scores
    return images


def genes_for(patient, outer, paths, y):
    """Select the family and penalty using only inner patient predictions."""
    train = patient != outer
    w = balanced(patient[train])
    z = scaled_labels(patient, y=y, outer=outer)
    for seed in SEEDS:
        candidates = crossfit(paths[seed], patient, outer)
        index = int(np.argmin(np.abs(candidates[:, train] - z[train]) @ w))
        yield seed, candidates[index, ~train]


def scale_for(patient, outer, images):
    # Each contributing model excludes both its validation patient and the outer test patient.
    scales = []
    for p in PATIENTS:
        if p == outer:
            continue
        train = tuple(q for q in PATIENTS if q not in (p, outer))
        scores = images[train][:, patient == p]
        scales.append(np.median(scores.std(0, ddof=1)))
    scale = float(np.mean(scales))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate ensemble scale")
    return scale


def correlation(a, b):
    # Keep mathematically tied per-cell scores tied across CPU log1p implementations.
    # Only rank statistics use this convention. MAE and training stay at full precision.
    return metrics(np.round(a, 12), np.round(b, 12))[1]


def evaluate(patient, slides, y, p, images, genes):
    test = patient == p
    z = (y[test] - y[~test].mean()) / y[~test].std()
    scale = scale_for(patient, p, images)
    scores = images[tuple(q for q in PATIENTS if q != p)][:, test]
    u, spread = scores.mean(0), scores.std(0, ddof=1)
    error = abs(u - z)
    q = np.array_split(spread.argsort(kind="stable"), 4)
    diagnostics = {
        "patient": p,
        "scale": scale,
        "median_sd": np.median(spread),
        "sd_error_spearman": correlation(error, spread),
        "low_sd_mae": error[q[0]].mean(),
        "high_sd_mae": error[q[-1]].mean(),
        "observed": y[test].mean(),
        "image_mean": u.mean() * y[~test].std() + y[~test].mean(),
        "seed_mae_mean": abs(scores - z).mean(),
    }
    rows = []
    arrays = {
        "indices": np.flatnonzero(test),
        "predictions": scores,
        "sd": spread,
        "scale": scale,
    }
    perm = np.stack([shuffle_within_slides(slides[test], i) for i in range(32)])
    for panel, g in genes:
        policies = weights(g, u, spread, scale)
        arrays[f"genes_{panel}"] = g
        for method, w in policies.items():
            pred = g + w * (u - g)
            mae, rho = np.mean(abs(z - pred)), correlation(z, pred)
            # Shuffle only the uncertainty proxy; keep image and gene predictions paired.
            shuffle_w = weights(g, u, spread[perm], scale)[method]
            null = abs(g + shuffle_w * (u - g) - z).mean()
            rows.append(
                {
                    "patient": p,
                    "panel": panel,
                    "method": method,
                    "mae": mae,
                    "bias": (pred - z).mean(),
                    "spearman": rho,
                    "weight": w.mean(),
                    "shuffled_sd_mae": null,
                    "gain_over_shuffle": null - mae,
                }
            )
    return diagnostics, rows, arrays


def summary(rows, groups):
    out = []
    for group in groups:
        for method in METHODS:
            sub = [
                r
                for r in rows
                if r["method"] == method and (group == "all" or r["patient"] == group)
            ]
            assert len(sub) == (12 if group == "all" else 3)
            out.append(
                {
                    "patient": group,
                    "method": method,
                    **{
                        k: np.mean([r[k] for r in sub])
                        for k in (
                            "mae",
                            "bias",
                            "spearman",
                            "weight",
                            "shuffled_sd_mae",
                            "gain_over_shuffle",
                        )
                    },
                }
            )
    return out


def main():
    stem = "phase5"
    patient, slides, means, _, targets, y = load()
    paths = gene_paths(patient, means, targets, y)
    images = read_images(patient)
    rows, diagnostics = [], []
    for p in PATIENTS:
        diag, obs, arrays = evaluate(
            patient, slides, y, p, images, genes_for(patient, p, paths, y)
        )
        diagnostics.append(diag)
        rows.extend(obs)
        np.savez(OUT / f"{stem}_{p}.npz", **arrays, manifest=digest(), seeds=TRAIN)
    report = summary(rows, (*PATIENTS, "all"))
    save(f"{stem}_metrics.csv", rows)
    save(f"{stem}_diagnostics.csv", diagnostics)
    save(f"{stem}_summary.csv", report)
    for r in report:
        print(
            r["patient"],
            r["method"],
            *[round(r[k], 6) for k in ("mae", "weight", "gain_over_shuffle")],
        )


if __name__ == "__main__":
    main()
