"""Reload the three GPU-trained heads and adapters on CPU for every patient."""

import csv
import json
import zipfile

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from morphoniche.ridge import save
from morphoniche.vision.transfer import (
    DEST,
    OUT,
    STORE,
    add_adapters,
    backbone,
    fingerprint,
    finish,
    normalize,
    prefix,
)


@torch.no_grad()
def verify():
    with (OUT / "phase6_sections.csv").open() as f:
        secs = list(csv.DictReader(f))
    keys = [r["section"] for r in secs]
    imgs = []
    for k in keys:
        with zipfile.ZipFile(STORE / f"{k}.npz") as z, z.open("images.npy") as f:
            version = np.lib.format.read_magic(f)
            assert version == (1, 0)
            shape, order, dtype = np.lib.format.read_array_header_1_0(f)
            assert not order and shape[1:] == (224, 224, 3) and dtype == np.uint8
            imgs.append(np.frombuffer(f.read(224 * 224 * 3), dtype).reshape(shape[1:]))
    model = backbone("cpu", attention="eager")
    x = torch.cat(
        [
            prefix(model, normalize(imgs[i : i + 2], "cpu"))
            for i in range(0, len(keys), 2)
        ]
    )
    blocks = model.encoder.layer[-4:]
    add_adapters(blocks)
    head = nn.Linear(384, 1)
    params = {
        a + "." + n: v
        for a, m in (("blocks", blocks), ("head", head))
        for n, v in m.named_parameters()
        if v.requires_grad
    }
    rows = []
    for i, row in enumerate(
        json.loads((OUT / "phase6_training.json").read_text())["runs"]
    ):
        file = DEST / str(row["seed"]) / "external_lora.safetensors"
        assert fingerprint(file) == row["weights"]
        state = load_file(str(file))
        assert set(params) == set(state)
        for name, param in params.items():
            param.copy_(state[name])
        pred = torch.cat(
            [
                head(finish(blocks, model.layernorm, x[j : j + 2])).flatten()
                for j in range(0, len(keys), 2)
            ]
        ).numpy()
        for k, val in zip(keys, pred, strict=True):
            with np.load(DEST / f"{k}.npz") as f:
                assert int(f["seeds"][i]) == row["seed"]
                gpu = float(f["scores"][i, 0])
            rows.append(
                {
                    "section": k,
                    "seed": row["seed"],
                    "gpu": gpu,
                    "cpu": val,
                    "delta": abs(gpu - val),
                }
            )
    err = max(r["delta"] for r in rows)
    print(len(rows), "independent predictions, maximum difference", err)
    assert err < 0.001 and len(rows) == 39
    save("phase6_reload.csv", rows)


if __name__ == "__main__":
    verify()
