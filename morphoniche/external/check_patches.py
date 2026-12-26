"""Independent patch and registration checks on actual extracted RGB fields."""

import hashlib

import h5py
import numpy as np

from morphoniche.cameo.images import image_at, load_cache
from morphoniche.external.images import nuclear
from morphoniche.external.niches import INDEX, RAW, STORE, cv, eligible, save_csv
from morphoniche.external.register import stain


def imhash(im):
    return hashlib.sha256(np.ascontiguousarray(im).tobytes()).digest()


def validate():
    data, offsets, _, _ = load_cache()
    known = {imhash(image_at(data, offsets, i)) for i in range(len(offsets) - 1)}
    del data
    rows = []
    for k in eligible():
        r = INDEX[k]
        d = nuclear(r)
        with np.load(STORE / f"{k}.npz") as f, np.load(STORE / f"{k}_plan.npz") as plan:
            images = f["images"]
            sizes = f["sizes"]
            assert len(images) == len(sizes)
            np.testing.assert_array_equal(f["grid"], plan["grid"][f["selected"]])
            checks = np.linspace(0, len(sizes) - 1, 5, dtype=int)
            edges = np.r_[0, plan["sizes"].cumsum()]
            ids = plan["cell_ids"]
            counts = f["counts"]
            with h5py.File(RAW / r["source"].split("/")[-1]) as file:
                m = file["matrix"]
                gene = m["features/feature_type"][:] == b"Gene Expression"
                mapping = {s: i for i, s in enumerate(m["barcodes"].asstr()[:])}
                ptr = m["indptr"][:]
                for index in checks:
                    i = f["selected"][index]
                    total = np.zeros(len(gene), int)
                    for bc in ids[edges[i] : edges[i + 1]]:
                        col = mapping[bc]
                        sl = slice(ptr[col], ptr[col + 1])
                        np.add.at(total, m["indices"][sl], m["data"][sl])
                    np.testing.assert_array_equal(total[gene], counts[index])
            hashes = {imhash(im) for im in images}
            overlap = len(known & hashes)
            known.update(hashes)
            # Coarse-to-fine consistency in the actual input crops, compared with a local shift.
            a = []
            b = []
            for (x, y), im in zip(f["grid"], images, strict=True):
                raw = stain(
                    cv.resize(im[:, :, ::-1], (28, 28), interpolation=cv.INTER_AREA)
                ).astype(float)
                ref = np.log1p(
                    d[y * 28 : y * 28 + 28, x * 28 : x * 28 + 28].astype(float)
                )
                a.append(raw[4:24, 4:24])
                b.append(ref)
            a = np.stack(a)
            b = np.stack(b)

            def standardized(arr):
                diff = arr - arr.mean(axis=(1, 2), keepdims=True)
                return diff / np.maximum(1e-5, arr.std(axis=(1, 2), keepdims=True))

            a = standardized(a)

            def cc(x, y, a=a, b=b):
                return float(
                    np.mean(a * standardized(b[:, 4 + y : 24 + y, 4 + x : 24 + x]))
                )

            aligned = cc(0, 0)
            shifted = np.mean([cc(4, 0), cc(-4, 0), cc(0, -4), cc(0, 4)])
            rows.append(
                {
                    "section": k,
                    "fields": len(images),
                    "exact_overlap": overlap,
                    "within_duplicates": len(images) - len(hashes),
                    "checked_sums": len(checks),
                    "dapi_cc": aligned,
                    "cc_shift_6_8um": shifted,
                }
            )
            print(
                k,
                len(images),
                overlap,
                len(images) - len(hashes),
                round(aligned, 3),
                round(shifted, 3),
            )
    save_csv("phase6_patch_checks.csv", rows)
    assert all(
        r["exact_overlap"] == r["within_duplicates"] == 0
        and r["dapi_cc"] > r["cc_shift_6_8um"]
        for r in rows
    )


if __name__ == "__main__":
    validate()
