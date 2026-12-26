"""Compare attention gradients, require independent exact repeats, then fit rank 8."""

import argparse
import copy
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import transformers
from safetensors.torch import load_file

from morphoniche.cameo.images import digest
from morphoniche.gates import TRAIN_SEEDS
from morphoniche.paths import ROOT
from morphoniche.ridge import PATIENTS, load, split_indices
from morphoniche.vision.encoder import (
    BATCH,
    EPOCHS,
    REVISION,
    SEED,
    add_adapters,
    backbone,
    encode,
    finish,
    fit,
)

RUN = ROOT / "models" / "phase5"
REPEAT = ("P3", "P1", "P2", "P4", "P3_P4")


def fingerprint(path):
    # Hash tensor values in a canonical order, independent of metadata key order.
    h = hashlib.sha256()
    for name, tensor in sorted(load_file(str(path)).items()):
        h.update(name.encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def configure():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG before starting Python")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def gradients(model, tokens, labels):
    """Hold weights and examples fixed across eight backward passes."""
    torch.manual_seed(SEED)
    head = torch.nn.Linear(384, 1).cuda()
    blocks = copy.deepcopy(model.encoder.layer[-4:])
    add_adapters(blocks)
    blocks.cuda()
    params = [p for p in blocks.parameters() if p.requires_grad]
    rows = []
    for _ in range(8):
        pred = head(finish(blocks, model.layernorm, tokens)).flatten()
        loss = torch.nn.functional.huber_loss(pred, labels)
        grad = torch.autograd.grad(loss, params)
        rows.append(torch.cat([pred.detach(), *(g.flatten() for g in grad)]).cpu())
    x = torch.stack(rows)
    if not torch.isfinite(x).all():
        raise ValueError("Invalid gradients")
    return {
        "attention": model.config._attn_implementation,
        "forward_max_delta": (x[:, :BATCH] - x[0, :BATCH]).abs().max().item(),
        "gradient_max_delta": (x[:, BATCH:] - x[0, BATCH:]).abs().max().item(),
        "unique_gradients": len({row[BATCH:].numpy().tobytes() for row in x}),
    }


def probe(patient, slides, y):
    # Phase 4 precision, identical activations and optimizer inputs. Vary attention alone.
    torch.set_float32_matmul_precision("high")
    model = backbone("cuda")
    train = np.flatnonzero(patient != "P3")
    ids = train[np.random.default_rng(SEED).permutation(len(train))[:BATCH]]
    z = (y[ids] - y[train].mean()) / y[train].std()
    labels = torch.tensor(z, device="cuda", dtype=torch.float32)
    tokens = encode(model, slides)[0][ids]
    report = {"auto": gradients(model, tokens, labels)}
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        report["math_only"] = gradients(model, tokens, labels)
    eager = backbone("cuda", attention="eager")
    report["eager"] = gradients(eager, tokens, labels)
    configure()
    report["strict_eager"] = gradients(eager, tokens, labels)
    print(report, flush=True)
    (RUN / "probe.json").write_text(json.dumps(report, indent=2))
    if report["strict_eager"]["unique_gradients"] != 1:
        raise RuntimeError("Unstable strict gradients")


def run(stage):
    start = time.monotonic()
    patient, slides, _, _, _, y = load()
    if stage == "probe":
        RUN.mkdir(parents=True, exist_ok=False)
        probe(patient, slides, y)
        return
    configure()
    model = backbone("cuda", attention="eager")
    tokens, features = encode(model, slides)
    splits = {
        "_".join(p for p in PATIENTS if p not in key): mask
        for key, mask in split_indices(patient)
    }
    tasks = [(tag, SEED) for tag in REPEAT]
    if stage == "confirm":
        tasks.reverse()
    if stage == "ensemble":
        if not (RUN / "verified.json").exists():
            raise RuntimeError("Missing independent repeat check")
        tasks = [
            (tag, seed)
            for tag in splits
            for seed in TRAIN_SEEDS
            if (tag, seed) not in tasks
        ]
    folder = RUN / stage
    folder.mkdir()
    records = []
    for tag, seed in tasks:
        dest = folder / str(seed)
        dest.mkdir(exist_ok=True)
        mask = splits[tag]
        z = (y - y[mask].mean()) / y[mask].std()
        pred, losses, n = fit(
            model,
            tokens,
            features,
            z,
            np.flatnonzero(mask),
            np.flatnonzero(~mask),
            tag,
            True,
            rank=8,
            seed=seed,
            checkpoint_dir=dest,
        )
        checksum = fingerprint(dest / f"{tag}_lora.safetensors")
        np.save(dest / f"{tag}.npy", pred)
        record = {
            "excluded": tag,
            "seed": seed,
            "parameters": n,
            "losses": losses,
            "weights": checksum,
            "scores": hashlib.sha256(pred.tobytes()).hexdigest(),
        }
        if stage == "confirm":
            baseline = json.loads((RUN / "baseline.json").read_text())["fits"]
            previous = next(r for r in baseline if r["excluded"] == tag)
            if record != previous:
                raise RuntimeError(f"Repeat failed on {tag}: {record} vs {previous}")
        records.append(record)
        print(
            stage, len(records), "/", len(tasks), tag, seed, checksum[:12], flush=True
        )
    report = {
        "stage": stage,
        "manifest": digest(),
        "revision": REVISION,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "attention": model.config._attn_implementation,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "precision": torch.get_float32_matmul_precision(),
        "batch": BATCH,
        "epochs": EPOCHS,
        "seconds": time.monotonic() - start,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "fits": records,
    }
    (RUN / f"{stage}.json").write_text(json.dumps(report, indent=2))
    if stage == "confirm":
        (RUN / "verified.json").write_text(
            json.dumps({"exact_repeats": REPEAT, "manifest": digest()})
        )
    if stage == "ensemble":
        for tag, mask in splits.items():
            scores = np.full((len(TRAIN_SEEDS), len(y)), np.nan)
            for j, seed in enumerate(TRAIN_SEEDS):
                source = "baseline" if tag in REPEAT and seed == SEED else "ensemble"
                scores[j, ~mask] = np.load(RUN / source / str(seed) / f"{tag}.npy")
            np.savez(
                RUN / f"exclude_{tag}.npz",
                scores=scores,
                seeds=TRAIN_SEEDS,
                train=np.unique(patient[mask]),
                manifest=digest(),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("probe", "baseline", "confirm", "ensemble"))
    run(parser.parse_args().stage)
