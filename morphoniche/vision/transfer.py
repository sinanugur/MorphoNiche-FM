"""Full-source deterministic fits followed by external inference. No external marker input."""

import copy
import csv
import hashlib
import json
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from morphoniche.cameo.images import digest
from morphoniche.gates import TRAIN_SEEDS
from morphoniche.paths import OUT, ROOT
from morphoniche.ridge import load
from morphoniche.vision.encoder import (
    BATCH,
    REVISION,
    add_adapters,
    backbone,
    encode,
    finish,
    fit,
    normalize,
    prefix,
)
from morphoniche.vision.repeat import configure, fingerprint

STORE = ROOT / "data/GSE311609/niches"
DEST = ROOT / "models/phase6"


def lock():
    return hashlib.sha256(
        (ROOT / "PHASE6_PROTOCOL.md").read_bytes()
        + (OUT / "phase6_registration.csv").read_bytes()
    ).hexdigest()


def train():
    DEST.mkdir(exist_ok=False)
    patient, slides, _, _, _, y = load()
    assert len(y) == 3584
    model = backbone("cuda", attention="eager")
    tokens, features = encode(model, slides)
    runs = []
    for seed in TRAIN_SEEDS:
        dest = DEST / str(seed)
        dest.mkdir()
        # The extra first-row prediction is used solely for a checkpoint consistency check.
        audit_pred, loss, count = fit(
            model,
            tokens,
            features,
            (y - y.mean()) / y.std(),
            np.arange(len(y)),
            np.array([0]),
            "external",
            True,
            seed=seed,
            rank=8,
            checkpoint_dir=dest,
        )
        assert count == 49537
        runs.append(
            {
                "seed": seed,
                "loss": loss,
                "weights": fingerprint(dest / "external_lora.safetensors"),
                "audit": float(audit_pred[0]),
            }
        )
        print("completed training", seed, loss[-1], flush=True)
    report = {
        "source": digest(),
        "lock": lock(),
        "patients": np.unique(patient).tolist(),
        "n": len(y),
        "mu": float(y.mean()),
        "sd": float(y.std()),
        "runs": runs,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "backbone": REVISION,
        "precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "attention": model.config._attn_implementation,
    }
    (OUT / "phase6_training.json").write_text(json.dumps(report, indent=2))


@torch.no_grad()
def predict():
    report = json.loads((OUT / "phase6_training.json").read_text())
    assert report["lock"] == lock() and report["source"] == digest()
    model = backbone("cuda", attention="eager")
    experts = []
    for row in report["runs"]:
        blocks = copy.deepcopy(model.encoder.layer[-4:])
        add_adapters(blocks)
        head = nn.Linear(384, 1)
        weights = {
            a + "." + name: v
            for a, m in (("blocks", blocks), ("head", head))
            for name, v in m.named_parameters()
            if v.requires_grad
        }
        file = DEST / str(row["seed"]) / "external_lora.safetensors"
        assert fingerprint(file) == row["weights"]
        state = load_file(str(file))
        assert set(weights) == set(state)
        for name, v in weights.items():
            v.copy_(state[name])
        experts.append((blocks.eval().cuda(), head.eval().cuda()))
    with (OUT / "phase6_sections.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 13
    for r in rows:
        k = r["section"]
        with np.load(STORE / f"{k}.npz") as a:
            im = a["images"]
            assert str(a["lock"]) == lock() and len(im) == int(r["included"])
            grid = a["grid"]
        parts = []
        for i in range(0, len(im), BATCH):
            tokens = prefix(model, normalize(im[i : i + BATCH], "cuda"))
            parts.append(
                torch.stack(
                    [
                        head(finish(blocks, model.layernorm, tokens)).flatten()
                        for blocks, head in experts
                    ]
                )
                .cpu()
                .numpy()
            )
        pred = np.concatenate(parts, axis=1)
        assert np.isfinite(pred).all()
        np.savez(
            DEST / f"{k}.npz", scores=pred, grid=grid, seeds=TRAIN_SEEDS, lock=lock()
        )
        print("inference", k, pred.shape, flush=True)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    configure()
    {"train": train, "predict": predict}[sys.argv[1]]()
