"""Infer column names only where unique, exact matched-cell count vectors support them."""

import csv
import gzip
import json

import h5py
import numpy as np

from morphoniche.cameo.audit import DATA, OUT


def matched_counts(rep):
    folder = DATA / "reference" / f"Sample1_replicate{rep}"
    with np.load(OUT / f"Rep{rep}.npz") as sample:
        xy, x = sample["xy"], sample["x"]
    # Reject collisions in the reference and avoid counting overlapping cells twice.
    by_xy = {tuple(p): i for i, p in enumerate(xy.tolist())}
    hits = {}
    with gzip.open(folder / "cells.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            p = int(float(row["x_centroid"])), int(float(row["y_centroid"]))
            if p in by_xy:
                hits[p] = row["cell_id"] if p not in hits else None
    pairs = [(by_xy[p], c) for p, c in hits.items() if c is not None]
    if len(pairs) < 100:
        raise ValueError(f"Insufficient coordinate matches: {len(pairs)}")
    with h5py.File(folder / "cell_feature_matrix.h5") as h:
        m = h["matrix"]
        genes = m["features/feature_type"][:] == b"Gene Expression"
        names = m["features/name"][:].astype(str)[genes]
        mapping = {c.decode(): i for i, c in enumerate(m["barcodes"][:])}
        ptr, ids, values = (m[k][:] for k in ("indptr", "indices", "data"))
        raw = np.zeros((len(pairs), len(genes)), np.float32)
        for i, (_, barcode) in enumerate(pairs):
            j = mapping[barcode]
            region = slice(ptr[j], ptr[j + 1])
            raw[i, ids[region]] = values[region]
    return x[[i for i, _ in pairs]], raw[:, genes], names


def match(x, raw, names):
    lookup = {}
    for name, column in zip(names, raw.T):
        lookup.setdefault(column.tobytes(), []).append(str(name))
    result = []
    for col in x.T:
        matches = lookup.get(col.tobytes(), [])
        result.append(
            matches[0] if len(matches) == 1 and np.count_nonzero(col) >= 3 else None
        )
    return [g if g and result.count(g) == 1 else None for g in result]


if __name__ == "__main__":
    report = {}
    for rep in [1, 2]:
        x, raw, genes = matched_counts(rep)
        names = match(x, raw, genes)
        print(rep, len(x), len(genes), sum(bool(g) for g in names), names[:15])
        report[f"Rep{rep}"] = {"cells": len(x), "names": names}
    (OUT / "gene_evidence.json").write_text(json.dumps(report, indent=2) + "\n")
