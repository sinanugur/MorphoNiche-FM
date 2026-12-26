"""Construct externally registered, polygon-matched niches using the locked protocol."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import shapely as shp
from scipy.sparse import csc_matrix

from morphoniche.cameo.order import verified_names
from morphoniche.external.download import DATA, OUT, RAW, ROOT
from morphoniche.external.images import INDEX, PIX, Scan, cv
from morphoniche.external.provenance import metadata, save_csv
from morphoniche.external.qc import eligible, maps, project

STORE = DATA / "niches"
PITCH = 224 * 0.2125
LOCK = ROOT / "PHASE6_PROTOCOL.md"


def lock():
    return hashlib.sha256(
        LOCK.read_bytes() + (OUT / "phase6_registration.csv").read_bytes()
    ).hexdigest()


def tissue(bgr):
    b, g, r = cv.split(bgr)
    return (g < 205) & (cv.subtract(cv.max(b, r), g) >= 10)


def fields(k, scan):
    from morphoniche.external.images import nuclear

    M, _, good = maps(k)
    rows, cols = nuclear(INDEX[k]).shape
    y, x = np.mgrid[: rows // 28, : cols // 28]
    grid = np.column_stack([x.ravel(), y.ravel()])
    uv, dist = project(M, grid * 28 + 14, good)
    im = scan.overview()
    keep = (
        (dist <= 100)
        & (uv.min(1) > 21)
        & (uv[:, 0] < im.shape[1] - 21)
        & (uv[:, 1] < im.shape[0] - 21)
    )
    grid, uv = grid[keep], uv[keep]
    # Preview each exact field at the overview sampling rate, accounting for rotation.
    offset = np.mgrid[:28, :28][::-1].reshape(2, -1).T - 13.5
    shift = (offset @ M[:, :2].T).astype("f")
    coverage = []
    for subset in np.array_split(uv, max(1, len(uv) // 400)):
        coords = (subset[:, None, :] + shift - 0.5).astype("f")
        coverage.extend(tissue(cv.remap(im, coords, None, cv.INTER_LINEAR)).mean(1))
    ok = np.array(coverage) >= 0.5
    return grid[ok], uv[ok], M


def membership(r, grid):
    vertices = metadata(r, True)
    ids = vertices.cell_id.to_numpy()
    edges = np.r_[0, 1 + np.flatnonzero(ids[1:] != ids[:-1]), len(ids)]
    cellids = ids[edges[:-1]]
    if len(set(cellids)) != len(cellids):
        raise ValueError("Noncontiguous polygons")
    rings = shp.linearrings(
        vertices.iloc[:, 1:].to_numpy().astype(float),
        indices=np.repeat(np.arange(len(cellids)), np.diff(edges)),
    )
    polygons = shp.polygons(rings)
    boxes = shp.box(*(grid * PITCH).T, *((grid + 1) * PITCH).T)
    pairs = shp.STRtree(polygons).query(boxes, predicate="intersects")
    counts = np.bincount(pairs[0], minlength=len(grid))
    order = pairs[0].argsort()
    return cellids, pairs[1, order], np.r_[0, counts.cumsum()]


def select(k):
    scan = Scan(INDEX[k])
    grid, uv, M = fields(k, scan)
    ids, indices, ptr = membership(INDEX[k], grid)
    n = np.diff(ptr)
    pool = np.flatnonzero((n > 0) & (n <= 200))
    rng = np.random.default_rng(2041)
    chosen = np.array(
        [rng.choice(part) for part in np.array_split(pool, min(512, len(pool)))]
    )
    cells = np.concatenate([indices[ptr[i] : ptr[i + 1]] for i in chosen])
    np.savez(
        STORE / f"{k}_plan.npz",
        grid=grid[chosen],
        uv=uv[chosen],
        M=M,
        cell_ids=ids[cells].astype(str),
        sizes=n[chosen],
        eligible=len(pool),
        lock=lock(),
    )
    print(
        k,
        "eligible",
        len(pool),
        "sample",
        len(chosen),
        "mean cells",
        round(n[chosen].mean(), 2),
        flush=True,
    )


def read_crop(scan, center, M):
    # Read at the closest higher pyramid resolution, then rotate into Xenium axes.
    z = 2 if scan.czi else 1
    scale = PIX / scan.pitch
    side = int(np.ceil(scale * 42 / z)) * z
    origin = np.floor((center * scale - side / 2) / z).astype(int) * z
    img = scan.read((*origin, side, side), z)
    A = M[:, :2] * scale / (z * 8)
    offset = (center * scale - origin) / z - 0.5 - A @ np.array([111.5, 111.5])
    return cv.warpAffine(
        img,
        np.column_stack([A, offset]),
        (224, 224),
        flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
    )


def extract(k):
    r = INDEX[k]
    scan = Scan(r)
    with np.load(STORE / f"{k}_plan.npz") as plan:
        assert str(plan["lock"]) == lock()
        M, centers, grid, sizes = [plan[n] for n in ("M", "uv", "grid", "sizes")]
        cells = plan["cell_ids"]
        pool = int(plan["eligible"])
    ims = []
    keep = []
    coverage = []
    for i, center in enumerate(centers):
        img = read_crop(scan, center, M)
        fraction = tissue(img).mean()
        if fraction >= 0.5:
            keep.append(i)
            coverage.append(fraction)
            ims.append(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    if not keep:
        raise ValueError("No valid image fields in " + k)
    # Actual aggregated cell counts are read only after selection is locked.
    with h5py.File(RAW / r["source"].split("/")[-1]) as f:
        m = f["matrix"]
        rows = m["features/feature_type"][:] == b"Gene Expression"
        assert m["features/name"].asstr()[:][rows].tolist() == verified_names()
        bc = m["barcodes"].asstr()[:]
        order = bc.argsort()
        which = order[np.searchsorted(bc[order], cells)]
        assert (bc[which] == cells).all()
        mat = csc_matrix(
            (m["data"][:].astype(np.int32), m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:]),
        )
        percell = mat[:, which][rows, :].T.toarray()
        totals = np.add.reduceat(percell, np.r_[0, sizes.cumsum()[:-1]], axis=0)[keep]
    np.savez(
        STORE / f"{k}.npz",
        images=np.stack(ims),
        grid=grid[keep],
        sizes=sizes[keep],
        counts=totals,
        coverage=coverage,
        genes=verified_names(),
        selected=keep,
        lock=lock(),
    )
    print(k, "extracted", len(keep), flush=True)
    return {
        "section": k,
        "patient": r["patient"],
        "scan": Path(r["he"]).name,
        "eligible": pool,
        "sampled": len(sizes),
        "included": len(keep),
        "memberships": int(sizes[keep].sum()),
        "mean_coverage": np.mean(coverage),
    }


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True)
    sections = eligible()
    if sys.argv[1] == "plan":
        for k in sys.argv[2:] or sections:
            assert k in sections
            select(k)
    if sys.argv[1] == "extract":
        with ProcessPoolExecutor(max_workers=3) as pool:
            records = list(pool.map(extract, sections))
        save_csv("phase6_sections.csv", records)
