"""Offline CAMEO audit. Work one mapped shard at a time, without a datasets cache."""

import csv
import json
from collections import Counter, defaultdict
from io import BytesIO

import numpy as np
import pyarrow as pa
from PIL import Image

from morphoniche.paths import DATA, OUT

BREAST = "CAMEO-Breast"
REVISIONS = {BREAST: "72673793952c4fceceb287aaecaa38ae99611c09"}
# Slide-level Table 3 totals verify the input revision and keep replicates together.
SAMPLES = {
    "Rep1_vectorized_annotated": {
        "patient": "P1",
        "niches": 11122,
        "cell_memberships": 261661,
    },
    "Rep2_vectorized_annotated": {
        "patient": "P1",
        "niches": 7381,
        "cell_memberships": 170749,
    },
    "Sample2_vectorized_annotated": {
        "patient": "P2",
        "niches": 9101,
        "cell_memberships": 221766,
    },
    "TENX94_vectorized_annotated_noCT": {
        "patient": "P3",
        "niches": 18042,
        "cell_memberships": 545980,
    },
    "TENX96_vectorized_annotated_noCT": {
        "patient": "P3",
        "niches": 18277,
        "cell_memberships": 557757,
    },
    "TENX95_vectorized_annotated_allpolys_noCT": {
        "patient": "P4",
        "niches": 31154,
        "cell_memberships": 917241,
    },
    "TENX97_vectorized_annotated_allpolys_noCT": {
        "patient": "P4",
        "niches": 31693,
        "cell_memberships": 919345,
    },
}


def inventory(cohort):
    folder = DATA / cohort
    state = json.loads((folder / "state.json").read_text())
    files = [folder / x["filename"] for x in state["_data_files"]]
    if sorted(files) != sorted(folder.glob("*.arrow")) or len(files) != len(set(files)):
        raise ValueError("Unexpected or missing shards")
    for file in files:
        meta = folder / ".cache/huggingface/download" / (file.name + ".metadata")
        if not meta.exists() or meta.read_text().splitlines()[0] != REVISIONS[cohort]:
            raise ValueError(f"Unexpected revision for {file}")
    return files


def batches(file):
    with pa.memory_map(str(file)) as src:
        yield from pa.ipc.open_stream(src)


def folds():
    patients = sorted({s["patient"] for s in SAMPLES.values()})
    if len(patients) != 4 or "" in patients:
        raise ValueError("Require four resolved patients")
    for i, test in enumerate(patients):
        val = patients[(i + 1) % len(patients)]
        yield (
            test,
            {
                k: "test"
                if s["patient"] == test
                else "val"
                if s["patient"] == val
                else "train"
                for k, s in SAMPLES.items()
            },
        )


def read_niche(batch, i):
    """Read one row and return independent, unpadded arrays."""

    def matrix(key):
        a = batch.column(key)[i].values
        if (
            a.null_count
            or a.values.null_count
            or not np.all(np.diff(a.offsets) == len(a[0].values))
        ):
            raise ValueError(f"Ragged or missing {key}")
        return a.flatten().to_numpy().reshape(len(a), -1)

    mask = np.asarray(batch.column("mask")[i].as_py())
    x, xy, total = map(matrix, ("gexp", "cell_coords", "spot_gexp"))
    if (
        mask.dtype != bool
        or mask.shape != (200,)
        or not mask.any()
        or x.shape != (200, 280)
        or xy.shape != (200, 2)
        or total.shape != (1, 280)
    ):
        raise ValueError("Unexpected breast dimensions or empty mask")
    if np.any(x[~mask] != 0) or np.any(xy[~mask] != -1) or np.any(xy[mask] == -1):
        raise ValueError("Bad padding")
    valid = x[mask]
    if (
        not np.isfinite(valid).all()
        or (valid < 0).any()
        or (valid != np.floor(valid)).any()
        or not np.array_equal(valid.sum(0), total[0])
    ):
        raise ValueError("Counts inconsistent with raw pseudobulk")
    return xy[mask], valid


def audit_breast(files):
    counts, memberships, labels = Counter(), Counter(), defaultdict(Counter)
    # Sample small contiguous blocks to limit seeks on network storage.
    selected = {
        k: {
            i + j
            for i in np.linspace(0, int(s["niches"]) - 16, 8, dtype=int)
            for j in range(16)
        }
        for k, s in SAMPLES.items()
    }
    sampled = defaultdict(list)
    ranges, decoded, empty = [], Counter(), Counter()
    for file in files:
        start = 0
        for b in batches(file):
            names = b.column("name").to_pylist()
            annotation = b.column("annotation").to_pylist()
            mask = b.column("mask")
            if (
                mask.null_count
                or mask.values.null_count
                or np.any(np.diff(mask.offsets) != 200)
            ):
                raise ValueError("Invalid cell mask")
            sizes = (
                mask.flatten().to_numpy(zero_copy_only=False).reshape(-1, 200).sum(1)
            )
            for key in (
                "gexp",
                "spot_gexp",
                "image",
                "cell_coords",
                "img_embed",
                "annotation",
            ):
                if b.column(key).null_count:
                    raise ValueError(f"Null {key} in {file}")
            for i, name in enumerate(names):
                j = counts[name]
                if j in selected[name]:
                    xy, x = read_niche(b, i)
                    if len(sampled[name]) % 16 == 0:
                        with Image.open(
                            BytesIO(b.column("image")[i].as_py()["bytes"])
                        ) as im:
                            im.load()
                            if im.size != (224, 224) or im.mode != "RGB":
                                raise ValueError("Bad image")
                        decoded[name] += 1
                    emb = b.column("img_embed")[i].values.to_numpy().copy()
                    if emb.shape != (1024,) or not np.isfinite(emb).all():
                        raise ValueError("Invalid UNI")
                    sampled[name].append(
                        (xy, x, emb, annotation[i], file.name, start + i)
                    )
                counts[name] += 1
                memberships[name] += int(sizes[i])
                labels[name][annotation[i]] += 1
                empty[name] += int(sizes[i] == 0)
                if i == 0 or names[i - 1] != name:
                    ranges.append(
                        [
                            file.name,
                            start + i,
                            start + i,
                            name,
                            SAMPLES[name]["patient"],
                        ]
                    )
                ranges[-1][2] += 1
            start += b.num_rows
            del b, mask
    for name, row in SAMPLES.items():
        if (counts[name], memberships[name]) != (
            int(row["niches"]),
            int(row["cell_memberships"]),
        ):
            raise ValueError(f"Counts disagree with Table 3 for {name}")
    with (OUT / "breast_ranges.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["file", "start", "stop", "sample", "patient"])
        w.writerows(ranges)
    with (OUT / "folds.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["test_patient", "sample", "patient", "role"])
        for test, split in folds():
            for name, role in split.items():
                w.writerow([test, name, SAMPLES[name]["patient"], role])
    for name, rows in sampled.items():
        xy, x, emb, label, file, idx = zip(*rows)
        np.savez(
            OUT / (name.split("_")[0] + ".npz"),
            xy=np.vstack(xy),
            x=np.vstack(x),
            sizes=list(map(len, x)),
            uni=emb,
            label=label,
            shard=file,
            row=idx,
        )
    return {
        "niches": counts,
        "memberships": memberships,
        "labels": labels,
        "empty_masks": empty,
        "images_checked": decoded,
        "count_checks": {k: len(v) for k, v in sampled.items()},
    }


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cohort, audit = BREAST, audit_breast
    files = inventory(cohort)
    result = audit(files)
    report = dict(
        revision=REVISIONS[cohort],
        files={f.name: f.stat().st_size for f in files},
        **result,
    )
    print(
        cohort,
        len(files),
        sum(result["niches"].values()),
        result.get("matching_coord_and_count_rows"),
    )
    (OUT / f"{cohort}.json").write_text(json.dumps(report, indent=2) + "\n")
