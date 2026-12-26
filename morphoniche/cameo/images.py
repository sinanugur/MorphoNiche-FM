"""Cache original CAMEO image bytes for the exact Phase 2 manifest."""

import csv
import hashlib
import io
from collections import defaultdict

import numpy as np
from PIL import Image

from morphoniche.cameo.audit import BREAST, DATA, OUT, batches, inventory

MANIFEST = OUT / "phase2_sample.csv"
CACHE = DATA / "phase3_images.npz"


def digest():
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def load_cache():
    with np.load(CACHE) as d:
        if d["manifest"].item() != digest():
            raise ValueError("Image order does not match Phase 2")
        return d["data"], d["offsets"], d["coords"], d["labels"]


def image_at(data, offsets, i):
    with Image.open(io.BytesIO(data[offsets[i] : offsets[i + 1]])) as im:
        if im.mode != "RGB" or im.size != (224, 224):
            raise ValueError("Invalid H&E shape")
        return np.asarray(im)


def extract(path, rows, stream, counts, embeddings):
    offset = 0
    for b in batches(path):
        for row in rows:
            j = int(row["row"]) - offset
            if not 0 <= j < b.num_rows:
                continue
            i = row["index"]
            mask = np.array(b.column("mask")[j].as_py(), bool)
            coords = (
                b.column("cell_coords")[j]
                .values.flatten()
                .to_numpy()
                .reshape(200, 2)
                .copy()
            )
            if (
                b.column("name")[j].as_py().split("_")[0] != row["slide"]
                or mask.sum() != int(row["cells"])
                or not np.array_equal(
                    counts[i], b.column("spot_gexp")[j].values.flatten().to_numpy()
                )
                or not np.array_equal(
                    embeddings[i], b.column("img_embed")[j].values.to_numpy()
                )
                or not np.allclose(
                    coords[mask].mean(0), [float(row["x_um"]), float(row["y_um"])]
                )
            ):
                raise ValueError(f"Manifest mismatch at {i}")
            coords[~mask] = -1
            stream.write(b.column("image")[j].as_py()["bytes"])
            yield i, stream.tell(), coords, b.column("annotation")[j].as_py()
        offset += b.num_rows


def main():
    by_file = defaultdict(list)
    with MANIFEST.open() as f:
        for i, r in enumerate(csv.DictReader(f)):
            by_file[r["shard"]].append(dict(r, index=i))
    with np.load(OUT / "phase2.npz") as d:
        counts, uni = d["counts"], d["uni"]
    temporary = CACHE.with_suffix(".part")
    with temporary.open("wb") as stream:
        records = [
            r
            for p in inventory(BREAST)
            for r in extract(p, by_file[p.name], stream, counts, uni)
        ]
    indices, ends, coords, labels = zip(*records)
    if list(indices) != list(range(len(counts))):
        raise ValueError("Missing or reordered rows")
    data = np.memmap(temporary, dtype="uint8", mode="r")
    np.savez(
        CACHE,
        data=data,
        offsets=[0, *ends],
        coords=coords,
        labels=labels,
        manifest=digest(),
    )
    print(len(records), len(data), digest())
    del data
    temporary.unlink()


if __name__ == "__main__":
    main()
