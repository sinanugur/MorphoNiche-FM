"""Deterministic sampling disjoint from the pilot, with no label-based selection."""

import csv
import json

import numpy as np

from morphoniche.cameo.audit import BREAST, OUT, SAMPLES, batches, inventory
from morphoniche.cameo.order import verified_names

SEED = 2041
PER_SLIDE = 512
CACHE = OUT / "phase2.npz"


def select(n, skip, rng):
    # One draw per equal-length stratum in the sequence of eligible niches.
    pool = np.setdiff1d(np.arange(n), skip)
    if len(pool) < PER_SLIDE:
        raise ValueError("Too few rows")
    return np.array([rng.choice(block) for block in np.array_split(pool, PER_SLIDE)])


def selection():
    with (OUT / "breast_ranges.csv").open() as f:
        ranges = list(csv.DictReader(f))
    rng = np.random.default_rng(SEED)
    plan = {}
    for name, info in SAMPLES.items():
        slide = name.split("_")[0]
        with np.load(OUT / f"{slide}.npz") as data:
            pilot = set(zip(data["shard"], data["row"]))
        records = [
            (r["file"], i)
            for r in ranges
            if r["sample"] == name
            for i in range(int(r["start"]), int(r["stop"]))
        ]
        if len(records) != int(info["niches"]) or not pilot.issubset(records):
            raise ValueError("Inconsistent pilot or shard ranges")
        skip = [j for j, k in enumerate(records) if k in pilot]
        for index in select(len(records), skip, rng):
            file, row = records[index]
            plan.setdefault(file, {})[row] = name
    return plan


def read_shard(path, wanted):
    offset = 0
    for b in batches(path):
        rows = sorted(j - offset for j in wanted if offset <= j < offset + b.num_rows)
        if rows:

            def values(key, width, b=b, rows=rows):
                array = b.column(key)
                if key in ("spot_gexp", "cell_coords"):
                    array = array.flatten()
                return (
                    array.flatten()
                    .to_numpy(zero_copy_only=False)
                    .reshape(b.num_rows, width)[rows]
                )

            counts = values("spot_gexp", 280)
            uni = values("img_embed", 1024)
            mask = values("mask", 200)
            coords = values("cell_coords", 400).reshape(-1, 200, 2)
            sizes = mask.sum(1)
            if (
                np.any(sizes == 0)
                or not np.isfinite(uni).all()
                or not np.isfinite(counts).all()
                or np.any(counts < 0)
                or np.any(counts != np.floor(counts))
            ):
                raise ValueError("Bad features")
            centers = (coords * mask[:, :, None]).sum(1) / sizes[:, None]
            for i, j in enumerate(rows):
                name = b.column("name")[j].as_py()
                if name != wanted[offset + j]:
                    raise ValueError("Unexpected slide")
                yield (
                    path.name,
                    offset + j,
                    name.split("_")[0],
                    SAMPLES[name]["patient"],
                    sizes[i],
                    *centers[i],
                    counts[i],
                    uni[i],
                )
        offset += b.num_rows


def main():
    names = verified_names()
    plan = selection()
    rows = [r for path in inventory(BREAST) for r in read_shard(path, plan[path.name])]
    if len(rows) != PER_SLIDE * len(SAMPLES):
        raise ValueError("Missing rows")
    with (OUT / "phase2_sample.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["shard", "row", "slide", "patient", "cells", "x_um", "y_um"])
        w.writerows(r[:7] for r in rows)
    _, _, slide, patient, sizes, x, y, counts, uni = zip(*rows)
    np.savez(
        CACHE,
        genes=names,
        counts=counts,
        sizes=sizes,
        uni=uni,
        patient=patient,
        slide=slide,
    )
    grid = np.floor(np.column_stack((x, y)) / 500)
    coverage = {
        s: len(np.unique(grid[np.array(slide) == s], axis=0))
        for s in sorted(set(slide))
    }
    print(len(rows), "patches in 500 micron bins per slide", coverage)
    (OUT / "phase2_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")


if __name__ == "__main__":
    main()
