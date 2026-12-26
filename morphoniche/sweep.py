"""GPU experiment with separate two-patient fits for learning calibration and gates."""

import csv
import json
import time

import numpy as np
import torch

from morphoniche.cameo.images import digest
from morphoniche.gates import RANKS, SETTINGS, TRAIN_SEEDS, fuse, gene_paths, predict
from morphoniche.paths import OUT, ROOT
from morphoniche.ridge import (
    PATIENTS,
    load,
    metrics,
    save,
    shuffle_within_slides,
    split_indices,
)
from morphoniche.vision.encoder import BATCH, EPOCHS, REVISION, backbone, encode, fit

DIR = ROOT / "models" / "phase4"
PERMS = 32


def train_images(patient, slides, y):
    model = backbone("cuda")
    tokens, features = encode(model, slides)
    scores = {}
    runs = []
    for key, mask in split_indices(patient):
        name = "_".join(p for p in PATIENTS if p not in key)
        train = np.flatnonzero(mask)
        held = np.flatnonzero(~mask)
        z = (y - y[train].mean()) / y[train].std()
        scores[key] = np.full((len(SETTINGS), len(y)), np.nan)
        for i, (rank, seed) in enumerate(SETTINGS):
            dest = DIR / f"rank{rank}_seed{seed}"
            dest.mkdir(exist_ok=True, parents=True)
            pred, loss, n = fit(
                model,
                tokens,
                features,
                z,
                train,
                held,
                name,
                rank > 0,
                rank=rank,
                seed=seed,
                checkpoint_dir=dest,
            )
            if n != 385 + 6144 * rank:
                raise ValueError("Unexpected trainable parameter count")
            scores[key][i, held] = pred
            runs.append(
                {
                    "train": "+".join(key),
                    "excluded": name,
                    "rank": rank,
                    "seed": seed,
                    "n_train": len(train),
                    "trainable": n,
                    "loss": loss,
                    "mean": y[train].mean(),
                    "sd": y[train].std(),
                }
            )
            print(
                f"{len(runs)}/120 excluded={name} rank={rank} seed={seed} loss={loss[-1]:.4f}",
                flush=True,
            )
        save("phase4_training.csv", runs)
        np.savez(
            DIR / f"exclude_{name}.npz",
            scores=scores[key],
            train=key,
            manifest=digest(),
            settings=SETTINGS,
        )
    return scores


def evaluate(meta, params, g, u, z, slides):
    # Recompute gate weights on each shuffled image to break only local pairing.
    controls = {}
    for k in range(PERMS):
        perm = shuffle_within_slides(slides, k)
        for method, pred, _ in predict(meta, params, g, u[:, perm], slides):
            controls.setdefault(method, []).append(np.abs(pred - z).mean(1))
    out = []
    arrays = {}
    for method, pred, weight in predict(meta, params, g, u, slides):
        arrays[method] = pred
        arrays[method + "_weight"] = weight
        for j, row in enumerate(meta):
            mae, rho = metrics(z, pred[j])
            out.append(
                dict(
                    **row,
                    method=method,
                    mae=mae,
                    spearman=rho,
                    bias=(pred[j] - z).mean(),
                    image_weight=weight[j].mean(),
                    weight_sd=weight[j].std(),
                    shuffled_mae=np.mean(controls[method], axis=0)[j],
                )
            )
    return out, arrays


def fusion_run(patient, slides, means, targets, y, images, device):
    genes = gene_paths(patient, means, targets, y)
    results = []
    with (OUT / "phase2_metrics.csv").open() as f:
        original = {
            (r["patient"], int(r["seed"])): float(r["mae"])
            for r in csv.DictReader(f)
            if r["hidden"] == "75" and r["model"] == "genes"
        }
    for p in PATIENTS:
        meta, params, g, u, z = fuse(patient, slides, y, p, genes, images, device)
        rows, arrays = evaluate(meta, params, g, u, z, slides[patient == p])
        for row in rows:
            if row["method"] == "genes":
                np.testing.assert_allclose(
                    row["mae"], original[p, row["panel"]], atol=1e-7
                )
        results.extend(rows)
        save(f"phase4_{p}_parameters.csv", meta)
        np.savez(DIR / f"{p}_gate.npz", **params, manifest=digest())
        np.savez(
            OUT / f"phase4_{p}.npz",
            **arrays,
            manifest=digest(),
            indices=np.flatnonzero(patient == p),
        )
        print("Evaluated", p, flush=True)
    save("phase4_metrics.csv", results)


def main():
    start = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation required")
    torch.set_float32_matmul_precision("high")
    print("Device", torch.cuda.get_device_name(), flush=True)
    DIR.mkdir(exist_ok=True, parents=True)
    patient, slides, means, _, targets, y = load()
    images = train_images(patient, slides, y)
    trained = time.monotonic()
    fusion_run(patient, slides, means, targets, y, images, "cuda")
    run = {
        "revision": REVISION,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "seconds": time.monotonic() - start,
        "train_seconds": trained - start,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "ranks": RANKS,
        "seeds": TRAIN_SEEDS,
        "manifest": digest(),
        "epochs": EPOCHS,
        "batch": BATCH,
    }
    (OUT / "phase4_run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(run, flush=True)


if __name__ == "__main__":
    main()
