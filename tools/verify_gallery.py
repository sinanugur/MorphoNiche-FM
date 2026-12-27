"""Verify the README fields against the public 10x IDC slide and Xenium output bundle."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
import shapely
import tifffile
from PIL import Image
from scipy.sparse import csc_matrix

DOCS = Path(__file__).resolve().parents[1] / "docs"
PITCH = 0.2125  # micrometres per pixel
SIDE = 224
MARKERS = ("CD3E", "CD3G", "TRAC")
# Top-left pixel coordinates (x, y), intersecting cells, raw counts in MARKERS order.
FIELDS = {
    "a": (24305, 45803, 31, (0, 0, 0)),
    "b": (33489, 25195, 35, (0, 1, 15)),
    "c": (18032, 4139, 31, (41, 15, 55)),
}


def read_field(slide, x, y):
    """Each example fits within one native tile per colour plane."""
    planes = []
    for channel in range(3):
        page = slide.pages[channel]
        w, h = page.tilewidth, page.tilelength
        col, dx = divmod(x, w)
        row, dy = divmod(y, h)
        if dx + SIDE > w or dy + SIDE > h:
            raise ValueError("Field crosses a tile boundary")
        tile = row * ((page.imagewidth + w - 1) // w) + col
        slide.filehandle.seek(page.dataoffsets[tile])
        data = slide.filehandle.read(page.databytecounts[tile])
        values, _, _ = page.decode(data, tile)
        planes.append(values.squeeze()[dy : dy + SIDE, dx : dx + SIDE])
    return np.stack(planes, axis=2)


def read_counts(path):
    with h5py.File(path) as f:
        m = f["matrix"]
        genes = m["features/name"].asstr()[:].tolist()
        counts = csc_matrix(
            (m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:]
        )
        ids = m["barcodes"].asstr()[:].astype(int)
        return ids, counts[[genes.index(g) for g in MARKERS]].toarray().T


def verify(slide, folder):
    ids, counts = read_counts(folder / "cell_feature_matrix.h5")
    table = pq.read_table(folder / "cell_boundaries.parquet", use_threads=False)
    cells = table["cell_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(cells)) + 1, len(cells)]
    np.testing.assert_array_equal(ids, cells[starts[:-1]])
    vx, vy = (table[c].to_numpy() for c in ("vertex_x", "vertex_y"))
    # Reject distant polygons by their bounding boxes, then test exact intersections.
    bounds = [
        op.reduceat(v, starts[:-1]) for v in (vx, vy) for op in (np.minimum, np.maximum)
    ]
    xmin, xmax, ymin, ymax = bounds
    for label, (x, y, expected_n, expected_counts) in FIELDS.items():
        with Image.open(DOCS / f"he-{label}.png") as image:
            np.testing.assert_array_equal(read_field(slide, x, y), np.asarray(image))
        left, top, right, bottom = np.array([x, y, x + SIDE, y + SIDE]) * PITCH
        box = shapely.box(left, top, right, bottom)
        candidates = np.flatnonzero(
            (xmin <= right) & (xmax >= left) & (ymin <= bottom) & (ymax >= top)
        )
        hits = []
        for i in candidates:
            a, b = starts[i : i + 2]
            polygon = shapely.Polygon(np.column_stack((vx[a:b], vy[a:b])))
            if polygon.intersects(box):
                hits.append(i)
        totals = counts[hits].sum(0)
        np.testing.assert_equal(len(hits), expected_n)
        np.testing.assert_array_equal(totals, expected_counts)
        score = np.log1p(totals.sum() / len(hits))
        print(
            f"{label.upper()}  {len(hits)} cells  {totals.sum()} transcripts  score {score:.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slide", type=Path, help="Registered IDC H&E OME-TIFF")
    parser.add_argument(
        "folder", type=Path, help="Extracted IDC Xenium output directory"
    )
    args = parser.parse_args()
    with tifffile.TiffFile(args.slide) as slide:
        verify(slide, args.folder)
