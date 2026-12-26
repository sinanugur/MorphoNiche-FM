"""Locked external validation. Fit genes only on CAMEO and resample patients."""

import csv
import hashlib
import json

import numpy as np

from morphoniche.blend import weights
from morphoniche.cameo.images import digest
from morphoniche.cameo.order import verified_names
from morphoniche.ensemble import TRAIN, correlation
from morphoniche.paths import OUT, ROOT
from morphoniche.ridge import (
    ALPHAS,
    PATIENTS,
    SEEDS,
    fit_paths,
    load,
    panels,
    path,
    save,
    shuffle_within_slides,
    transform,
)

STORE = ROOT / "data/GSE311609/niches"
DEST = ROOT / "models/phase6"
METHODS = ("genes", "image", "fixed", "half", "uncertainty")


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def choose(patient, x, y):
    cv = fit_paths(x, y, patient, nonlinear=True)
    losses = []
    for held in PATIENTS:
        tr = tuple(p for p in PATIENTS if p != held)
        z, candidates = cv[tr, held]
        losses.append(abs(candidates - z[:, None]).mean(0))
    val = np.mean(losses, 0)
    idx = int(val.argmin())
    return idx, val


def refit(x, ext, y, idx):
    mask = np.arange(len(x) + len(ext)) < len(x)
    xx = transform(np.concatenate([x, ext]), mask)
    if idx >= len(ALPHAS):
        rng = np.random.default_rng(409)
        rff = np.cos(
            xx @ rng.normal(size=(xx.shape[1], 128)) + rng.uniform(0, 2 * np.pi, 128)
        ) * np.sqrt(2 / 128)
        xx = np.column_stack([xx, rff]) / np.sqrt(2)
    # Invalid external targets enforce the separation between fitting and scoring.
    return path(xx, np.r_[y, np.full(len(ext), np.nan)], mask)[:, idx % len(ALPHAS)]


def source_only():
    patient, _, means, _, targets, y = load()
    # Scale fixed from the four source test folds of Phase 5.
    spread = np.mean([float(r["median_sd"]) for r in read("phase5_diagnostics.csv")])
    models = []
    for panel in SEEDS:
        ids = panels(targets, panel)[75]
        assert len(ids) == 69 and not set(ids) & set(targets)
        x = np.log1p(means[:, ids])
        idx, val = choose(patient, x, y)
        models.append(
            {
                "panel": panel,
                "ids": ids.tolist(),
                "index": idx,
                "losses": val.tolist(),
                "family": "linear" if idx < len(ALPHAS) else "linear + RFF",
                "alpha": ALPHAS[idx % len(ALPHAS)],
            }
        )
    return (
        means,
        targets,
        y,
        {
            "models": models,
            "spread": float(spread),
            "manifest": digest(),
            "scale": y.std(),
            "center": y.mean(),
        },
    )


def external(targets, spec):
    report = json.loads((OUT / "phase6_training.json").read_text())
    lock = hashlib.sha256(
        (ROOT / "PHASE6_PROTOCOL.md").read_bytes()
        + (OUT / "phase6_registration.csv").read_bytes()
    ).hexdigest()
    assert report["lock"] == lock and report["source"] == spec["manifest"]
    np.testing.assert_allclose(
        [report["mu"], report["sd"]], [spec["center"], spec["scale"]], atol=1e-10
    )
    sections = read("phase6_sections.csv")
    eligible = [
        r["section"] for r in read("phase6_registration.csv") if r["accepted"] == "1"
    ]
    assert [r["section"] for r in sections] == eligible
    patients = []
    slides = []
    counts = []
    scores = []
    coords = []
    for row in sections:
        k = row["section"]
        with np.load(STORE / f"{k}.npz") as f, np.load(DEST / f"{k}.npz") as g:
            assert (
                str(f["lock"]) == str(g["lock"]) == lock
                and f["genes"].tolist() == verified_names()
            )
            assert tuple(g["seeds"]) == TRAIN
            np.testing.assert_array_equal(f["grid"], g["grid"])
            n = int(row["included"])
            assert len(np.unique(f["grid"], axis=0)) == n and g["scores"].shape == (
                3,
                n,
            )
            assert (
                (f["coverage"] >= 0.5).all()
                and (f["sizes"] >= 1).all()
                and (f["sizes"] <= 200).all()
            )
            patients.extend([row["patient"]] * n)
            slides.extend([k] * n)
            counts.append(f["counts"] / f["sizes"][:, None])
            scores.append(g["scores"].astype(float))
            coords.append(f["grid"])
    x = np.vstack(counts)
    y = np.log1p(x[:, targets].sum(1))
    return (
        sections,
        np.array(patients),
        np.array(slides),
        np.vstack(coords),
        x,
        (y - spec["center"]) / spec["scale"],
        np.hstack(scores),
    )


def aggregate(rows, keys, measures):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return [
        {
            **dict(zip(keys, key, strict=True)),
            **{m: float(np.mean([r[m] for r in sub])) for m in measures},
        }
        for key, sub in groups.items()
    ]


def summaries(rows, sections, seed=6017):
    measures = (
        "mae",
        "raw_mae",
        "bias",
        "rho",
        "weight",
        "gain",
        "shuffled_mae",
        "gain_pairing",
    )
    by_section = aggregate(rows, ("patient", "section", "method"), measures)
    by_patient = aggregate(by_section, ("patient", "method"), measures)
    overall = aggregate(by_patient, ("method",), measures)
    unique = sorted({r["patient"] for r in rows})
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(unique), size=(10000, len(unique)))
    for r in overall:
        vals = {
            t["patient"]: t["gain"] for t in by_patient if t["method"] == r["method"]
        }
        gains = np.array([vals[p] for p in unique])
        lo, hi = np.percentile(gains[ids].mean(1), [2.5, 97.5])
        r.update(
            ci_low=lo,
            ci_high=hi,
            improved=int((gains > 1e-12).sum()),
            patients=len(unique),
        )
    drop = []
    for scan in sorted({r["scan"] for r in sections}):
        removed = [r["section"] for r in sections if r["scan"] == scan]
        sub = [
            r
            for r in by_section
            if r["section"] not in removed and r["method"] == "fixed"
        ]
        vals = aggregate(sub, ("patient",), ["gain"])
        drop.append(
            {
                "omit": scan,
                "sections": "+".join(removed),
                "remaining_patients": len(vals),
                "gain": np.mean([a["gain"] for a in vals]),
            }
        )
    by_panel = aggregate(
        aggregate(rows, ("panel", "patient", "method"), measures),
        ("panel", "method"),
        measures,
    )
    return by_patient, overall, drop, by_panel


def main():
    train, targets, y, spec = source_only()
    (OUT / "phase6_source.json").write_text(json.dumps(spec, indent=2))
    sections, patients, slides, grid, x, z, scores = external(targets, spec)
    u, sd = scores.mean(0), scores.std(0, ddof=1)
    arrays = {
        "patient": patients,
        "section": slides,
        "grid": grid,
        "truth": z,
        "image_scores": scores,
    }
    records = []
    for model in spec["models"]:
        ids = model["ids"]
        g = refit(np.log1p(train[:, ids]), np.log1p(x[:, ids]), y, model["index"])
        assert np.isfinite(g).all()
        panel = model["panel"]
        arrays[f"gene_{panel}"] = g
        for row in sections:
            k = row["section"]
            j = slides == k
            gene, image, t, spread = g[j], u[j], z[j], sd[j]
            w = weights(gene, image, spread, spec["spread"])
            perm = np.stack([shuffle_within_slides(slides[j], i) for i in range(32)])
            shuffled = weights(gene, image[perm], spread[perm], spec["spread"])
            for method in METHODS:
                pred = gene + w[method] * (image - gene)
                null = gene + shuffled[method] * (image[perm] - gene)
                mae = abs(pred - t).mean()
                shuffled_mae = abs(null - t).mean()
                records.append(
                    {
                        "patient": row["patient"],
                        "section": k,
                        "panel": panel,
                        "method": method,
                        "mae": mae,
                        "raw_mae": mae * spec["scale"],
                        "bias": (pred - t).mean(),
                        "rho": correlation(pred, t),
                        "weight": w[method].mean(),
                        "gain": abs(gene - t).mean() - mae,
                        "shuffled_mae": shuffled_mae,
                        "gain_pairing": shuffled_mae - mae,
                    }
                )
    np.savez(DEST / "predictions.npz", **arrays)
    by_patient, overall, drop, by_panel = summaries(records, sections)
    for name, rows in [
        ("metrics", records),
        ("patients", by_patient),
        ("summary", overall),
        ("scan_sensitivity", drop),
        ("panels", by_panel),
    ]:
        save("phase6_" + name + ".csv", rows)
    for rec in overall:
        print(
            rec["method"],
            *[
                round(float(rec[k]), 6)
                for k in [
                    "mae",
                    "gain",
                    "ci_low",
                    "ci_high",
                    "gain_pairing",
                    "improved",
                ]
            ],
        )


if __name__ == "__main__":
    main()
