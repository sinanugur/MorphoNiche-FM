"""Verify the named breast panel against the upstream file identity and raw 10x cells."""

import csv
import hashlib
import json

import h5py
import numpy as np
import pyarrow.csv as pc

from morphoniche.cameo.audit import (
    BREAST,
    DATA,
    REVISIONS,
    SAMPLES,
    batches,
    inventory,
    read_niche,
)
from morphoniche.cameo.match import match
from morphoniche.paths import OUT, ROOT

BLOB = "3a8f5d11cf92cd62485588093d9f1960ee6fb7e5"
SOURCE = {
    "Rep1": "Sample1_replicate1",
    "Rep2": "Sample1_replicate2",
    "Sample2": "Sample2",
    "TENX94": "ILC",
    "TENX95": "IDC",
    "TENX96": "ILC_With_Addon",
    "TENX97": "IDC_With_Addon",
}
ORDER = ROOT / "breast_genes.csv"


def check_panel(names):
    if len(names) != 280 or len(set(names)) != 280 or not all(names):
        raise ValueError("Require 280 distinct named genes")
    content = ("gene\n" + "\n".join(names) + "\n").encode()
    if hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != BLOB:
        raise ValueError("Panel disagrees with upstream gene-order file")
    return content


def source_rows(folder, xy):
    table = pc.read_csv(
        folder / "cells.csv.gz",
        read_options=pc.ReadOptions(use_threads=False),
        convert_options=pc.ConvertOptions(
            include_columns=["cell_id", "x_centroid", "y_centroid"]
        ),
    )
    a, b = (table[k].to_numpy().astype(np.int64) for k in ("x_centroid", "y_centroid"))
    if min(b.min(), xy[:, 1].min()) < 0 or max(b.max(), xy[:, 1].max()) >= 100000:
        raise ValueError("Out-of-range centroid")
    key = a * 100000 + b
    order = key.argsort()
    sorted_key = key[order]
    q, idx = np.unique(xy.astype(np.int64) @ [100000, 1], return_index=True)
    lo, hi = (np.searchsorted(sorted_key, q, side=s) for s in ("left", "right"))
    keep = hi - lo == 1
    rows = order[lo[keep]]
    with h5py.File(folder / "cell_feature_matrix.h5") as h:
        m = h["matrix"]
        barcodes = m["barcodes"][:]
        ids = table["cell_id"].take(rows).to_numpy().astype("S")
        if not np.array_equal(barcodes[rows], ids):
            raise ValueError("Barcode order mismatch")
        genes = m["features/feature_type"][:] == b"Gene Expression"
        symbols = m["features/name"][:].astype(str)[genes].tolist()
        ptr, indices, values = (m[k][:] for k in ("indptr", "indices", "data"))
        raw = np.zeros((len(rows), len(genes)), np.float32)
        for i, j in enumerate(rows):
            region = slice(ptr[j], ptr[j + 1])
            raw[i, indices[region]] = values[region]
    return idx[keep], raw[:, genes], symbols


def extra_cells(slide, column):
    """Use positive patches for verification only, never as a sampling rule for evaluation."""
    with (OUT / "breast_ranges.csv").open() as f:
        shards = {
            r["file"] for r in csv.DictReader(f) if r["sample"].split("_")[0] == slide
        }
    extra = []
    for path in inventory(BREAST):
        if path.name not in shards:
            continue
        for batch in batches(path):
            total = (
                batch.column("spot_gexp")
                .flatten()
                .flatten()
                .to_numpy()
                .reshape(-1, 280)
            )
            for i in np.flatnonzero(total[:, column] > 0):
                if batch.column("name")[i].as_py().split("_")[0] == slide:
                    extra.append(read_niche(batch, int(i)))
                    if len(extra) == 16:
                        return extra
            del batch, total
    return extra


def verify(slide, names):
    with np.load(OUT / f"{slide}.npz") as sample:
        xy, x = sample["xy"], sample["x"]
    rare = {"Rep2": "UCP1", "TENX97": "PDCD1"}.get(slide)
    if rare:
        extra = extra_cells(slide, names.index(rare))
        xy = np.vstack([xy] + [p for p, _ in extra])
        x = np.vstack([x] + [v for _, v in extra])
    idx, raw, symbols = source_rows(DATA / "reference" / SOURCE[slide], xy)
    observed = x[idx]
    expected = raw[:, [symbols.index(g) for g in names]]
    recovered = match(observed, raw, symbols)
    mismatches = np.sum(observed != expected, axis=0)
    support = (observed > 0).sum(0)
    uncertain = [g for i, g in enumerate(names) if recovered[i] != g]
    result = {
        "source": SOURCE[slide],
        "enriched_for": rare,
        "positions": len(idx),
        "mismatch_count": int(mismatches.sum()),
        "exact_profiles": int(np.all(observed == expected, axis=1).sum()),
        "confirmed_columns": 280 - len(uncertain),
        "unresolved": uncertain,
        "positive_cells": support.tolist(),
    }
    print(
        slide,
        len(idx),
        result["mismatch_count"],
        uncertain[:15],
        len(uncertain),
        flush=True,
    )
    return result


def validate(report, names):
    check_panel(names)
    if report["revision"] != REVISIONS[BREAST] or report["upstream_gene_blob"] != BLOB:
        raise ValueError("Wrong release")
    if set(report["slides"]) != {s.split("_")[0] for s in SAMPLES}:
        raise ValueError("Incomplete coverage")
    for slide, row in report["slides"].items():
        if (
            row["source"] != SOURCE[slide]
            or row["mismatch_count"]
            or row["unresolved"]
            or row["confirmed_columns"] != 280
            or row["positions"] < 100
            or row["exact_profiles"] != row["positions"]
            or len(row["positive_cells"]) != 280
            or min(row["positive_cells"]) < 3
        ):
            raise ValueError(f"Insufficient source evidence for {slide}")


def verified_names():
    with ORDER.open() as f:
        names = [row["gene"] for row in csv.DictReader(f)]
    validate(json.loads((OUT / "order_verification.json").read_text()), names)
    return names


def main():
    names = json.loads((OUT / "gene_evidence.json").read_text())["Rep1"]["names"]
    content = check_panel(names)
    slides = {k: verify(k, names) for k in SOURCE}
    report = {
        "revision": REVISIONS[BREAST],
        "upstream_gene_blob": BLOB,
        "slides": slides,
    }
    validate(report, names)
    (OUT / "order_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    ORDER.write_bytes(content)


if __name__ == "__main__":
    main()
