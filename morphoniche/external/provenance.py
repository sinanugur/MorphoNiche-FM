"""Provenance and duplicate screens using only spatial metadata, before marker evaluation."""

import csv
import gzip
import hashlib
import io

import h5py
import numpy as np
import pyarrow.csv as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from morphoniche.cameo.order import SOURCE, verified_names
from morphoniche.external.download import OUT, RAW, ROOT, ROWS, fetch


def metadata(r, boundary=False):
    path = RAW / r["cells"].split("/")[-1]
    if boundary:
        path = path.with_name(path.name.replace("_cells.", "_cell_boundaries."))
    cols = (
        ["cell_id", "vertex_x", "vertex_y"]
        if boundary
        else ["cell_id", "x_centroid", "y_centroid"]
    )
    with gzip.open(path) as f:
        return pq.read_table(
            io.BytesIO(f.read()), columns=cols, use_threads=False
        ).to_pandas()


def signatures(xy):
    # Local geometry independent of translation, rotation, reflection and cell order.
    nn = cKDTree(xy).query(xy, k=7, workers=1)[0][:, 1:]
    # Saturated values only occur in exceptionally sparse regions.
    return (
        np.ascontiguousarray(np.clip(np.round(100 * nn), 0, 65535).astype("<u2"))
        .view("V12")
        .ravel()
    )


def save_csv(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    records = list(csv.DictReader((OUT / "phase6_downloads.csv").open()))
    for r in ROWS:
        records.append(fetch(r["cells"].replace("_cells.", "_cell_boundaries.")))
    assert (
        len(records)
        == len({r["url"] for r in records})
        == len({r["sha256"] for r in records})
        == 84
    )
    assert len(ROWS) == 19 and len({r["patient"] for r in ROWS}) == 17
    assert {r["section"] for r in ROWS if r["patient"] == "B1"} == {
        "B1_1",
        "B1_2",
        "B1_3",
    }
    # One fingerprint covers the 84 public downloads without distributing a section manifest.
    payload = "\n".join(sorted(r["sha256"] for r in records)).encode()
    expected = "4653821fdb966082b5f22d4de4f8390ff976bb3a158e7b14a9baa3446b7855fc"
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("The GEO inputs differ from the reference run")
    save_csv("phase6_files.csv", records)
    tags = []
    groups = []
    for k, folder in SOURCE.items():
        frame = pc.read_csv(
            ROOT / "data/reference" / folder / "cells.csv.gz",
            read_options=pc.ReadOptions(use_threads=False),
            convert_options=pc.ConvertOptions(
                include_columns=["x_centroid", "y_centroid"]
            ),
        )
        groups.append(signatures(frame.to_pandas().to_numpy()))
        tags.append(k)
    report = []
    for r in ROWS:
        frame = metadata(r)
        xy = frame.iloc[:, 1:].to_numpy().astype(float)
        assert np.isfinite(xy).all() and frame.cell_id.is_unique
        with h5py.File(RAW / r["source"].split("/")[-1]) as f:
            m = f["matrix"]
            assert set(m["barcodes"].asstr()[:]) == set(frame.cell_id)
            symbols = m["features/name"].asstr()[:][
                m["features/feature_type"][:] == b"Gene Expression"
            ]
            assert list(symbols) == verified_names()
        tags.append(r["section"])
        groups.append(signatures(xy))
        report.append(
            {
                "patient": r["patient"],
                "section": r["section"],
                "gsm": r["dataset"],
                "cells": len(xy),
                "coordinate_sha256": hashlib.sha256(xy.tobytes()).hexdigest(),
            }
        )
    # Count distinct shared six-neighbor signatures, including comparisons among external samples.
    codes = np.unique(np.concatenate(groups), return_inverse=True)[1]
    edges = np.cumsum([len(g) for g in groups])
    ids = np.split(codes, edges[:-1])
    present = np.zeros(codes.max() + 1, bool)
    comparisons = []
    for i in range(len(SOURCE), len(tags)):
        present[ids[i]] = True
        shared = []
        for j in range(i):
            count = int(present[ids[j]].sum())
            comparisons.append(
                {
                    "section": tags[i],
                    "reference": tags[j],
                    "matched_cells": count,
                    "reference_cells": len(ids[j]),
                }
            )
            if j < len(SOURCE):
                shared.append(count)
        present[ids[i]] = False
        report[i - len(SOURCE)]["max_source_matches"] = max(shared)
    print(
        "Matched signatures",
        max(r["matched_cells"] for r in comparisons),
        "external cells",
        sum(r["cells"] for r in report),
    )
    save_csv("phase6_provenance.csv", report)
    save_csv("phase6_duplicates.csv", comparisons)
    if any(r["matched_cells"] >= 0.01 * r["reference_cells"] for r in comparisons):
        raise ValueError("Investigate duplicate signal before proceeding")


if __name__ == "__main__":
    main()
