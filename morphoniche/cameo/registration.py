"""Test registration from CAMEO geometry and unmodified H&E. Never fit offsets to image signal."""

import csv
import json

import numpy as np

from morphoniche.cameo.images import MANIFEST, image_at, load_cache
from morphoniche.paths import OUT

PITCH = 224 * 0.2125
STEP = 4 * 0.2125
SHIFTS = np.arange(-9, 10)
ORIENTATIONS = (
    "identity",
    "ccw90",
    "ccw180",
    "ccw270",
    "flip_x",
    "transpose",
    "flip_y",
    "antitranspose",
)


def orient(a, name, axes=(0, 1)):
    """Transform stored image axes to match Xenium. Raw files stay untouched."""
    index = ORIENTATIONS.index(name)
    if index >= 4:
        a = np.flip(a, axis=axes[1])
    return np.rot90(a, index % 4, axes)


def edge_orient(edges, name):
    # Index each edge from the interior of a reference grid to avoid corner ambiguity.
    grid = orient(np.arange(25).reshape(5, 5), name)
    sides = [grid[0], grid[-1], grid[:, 0], grid[:, -1]]
    result = []
    for side in sides:
        j = [2, 22, 10, 14].index(side[2])
        result.append(edges[:, j, :: 1 if side[-1] > side[0] else -1])
    return np.stack(result, 1)


def orientation_scores(maps, relative):
    patch, cell = np.where(((relative >= 10) & (relative < 46)).all(2))
    x, y = np.floor(relative[patch, cell]).astype(int).T
    counts = np.bincount(patch, minlength=len(maps))
    out = {}
    for name in ORIENTATIONS:
        vals = orient(maps, name, (1, 2))[patch, y, x]
        means = np.bincount(patch, weights=vals, minlength=len(maps)) / np.maximum(
            counts, 1
        )
        out[name] = [
            float(means[part::2][counts[part::2] > 0].mean()) for part in (0, 1)
        ]
    return out


def geometry(xy):
    valid = (xy != -1).all(2)
    pos = xy.astype(float) + 0.5
    averages = (pos * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]
    phase = np.exp(2j * np.pi * averages / PITCH).mean(0)
    center = (np.angle(phase) / (2 * np.pi) % 1) * PITCH
    grid = np.rint((averages - center) / PITCH).astype(int)
    relative = (pos - (center + grid * PITCH)[:, None, :]) / STEP + 28
    relative[~valid] = -100
    return grid, relative, center, np.abs(phase)


def read_images(data, offsets):
    # Smooth at about one micron. Contrast is a stain proxy, not a segmentation.
    log = -np.log((np.arange(256, dtype=np.float32) + 1) / 256)
    maps = np.empty((len(offsets) - 1, 56, 56), np.float32)
    edges = np.empty((len(maps), 4, 224, 3), np.float32)
    for i in range(len(maps)):
        im = image_at(data, offsets, i)
        edges[i] = [im[0], im[-1], im[:, 0], im[:, -1]]
        r, g, b = im[::2, ::2].transpose(2, 0, 1)
        h = log[r] - log[b] + 0.35 * log[g]
        maps[i] = h.reshape(56, 2, 56, 2).mean((1, 3))
    strength = maps.mean((1, 2))
    a = np.pad(maps, ((0, 0), (1, 1), (1, 1)), mode="edge")
    maps = sum(a[:, i : i + 56, j : j + 56] for i in range(3) for j in range(3)) / 9
    maps -= maps.mean((1, 2), keepdims=True)
    maps /= np.maximum(maps.std((1, 2), keepdims=True), 1e-5)
    return maps, edges, strength


def edge_test(grid, edges):
    # Neighboring tiles from the same section should have continuous RGB borders.
    lookup = {tuple(p): i for i, p in enumerate(grid)}
    pairs = []
    for i, (x, y) in enumerate(grid):
        for loc, a, b in [((x + 1, y), 3, 2), ((x, y + 1), 1, 0)]:
            if loc in lookup:
                pairs.append((i, a, lookup[loc], b))
    i, a, j, b = np.array(pairs).T
    correct = np.abs(edges[i, a] - edges[j, b]).mean((1, 2))
    wrong = np.abs(edges[i, a] - edges[j, b, ::-1]).mean((1, 2))
    return {
        "adjacent_pairs": len(pairs),
        "unique_tiles": len(lookup),
        "edge_mae": float(np.median(correct)),
        "reversed_edge_mae": float(np.median(wrong)),
        "edge_win": float(np.mean(correct < wrong)),
    }


def scores(maps, relative):
    # Margin keeps the same interior centroids in every translation control.
    patch, cell = np.where(((relative >= 10) & (relative < 46)).all(2))
    x, y = np.floor(relative[patch, cell]).astype(int).T
    n = np.bincount(patch, minlength=len(maps))

    def pool(values):
        return np.bincount(patch, weights=values, minlength=len(maps)) / np.maximum(
            n, 1
        )

    profile = np.array(
        [
            [pool(maps[patch, y + dy, x + dx])[n > 0].mean() for dx in SHIFTS]
            for dy in SHIFTS
        ]
    )
    dy, dx = SHIFTS[list(np.unravel_index(profile.argmax(), profile.shape))]
    paired = pool(maps[patch, y, x])
    rotated = pool(maps[patch, 55 - y, 55 - x])
    null = np.mean([pool(maps[(patch + k) % len(maps), y, x]) for k in range(1, 33)], 0)
    result = {
        "interior_cells": len(x),
        "eligible_patches": int((n > 0).sum()),
        "center": float(paired[n > 0].mean()),
        "rotate180": float(rotated[n > 0].mean()),
        "slide_shift": float(null[n > 0].mean()),
        "peak": float(profile.max()),
        "dx_um": float(dx * STEP),
        "dy_um": float(dy * STEP),
        "paired_gt_rotate": float(np.mean(paired[n > 0] > rotated[n > 0])),
    }
    return result, profile, n, paired - null


def main():
    data, offsets, coords, _labels = load_cache()
    with MANIFEST.open() as f:
        slide = np.array([r["slide"] for r in csv.DictReader(f)])
    maps, edges, strength = read_images(data, offsets)
    report, profiles = {}, {}
    support = np.zeros(len(maps), int)
    alignment = np.zeros(len(maps))
    for s in np.unique(slide):
        idx = slide == s
        grid, relative, origin, phase = geometry(coords[idx])
        candidates = orientation_scores(maps[idx], relative)
        name = max(candidates, key=lambda k: candidates[k][0])
        second = max((v[1] for k, v in candidates.items() if k != name))
        if candidates[name][1] <= second:
            raise ValueError(f"Orientation inconsistent on {s}")
        aligned = orient(maps[idx], name, (1, 2))
        stats, profiles[s], support[idx], alignment[idx] = scores(aligned, relative)
        stats.update(
            edge_test(grid, edge_orient(edges[idx], name)),
            center_mod_um=origin.tolist(),
            grid_strength=phase.tolist(),
            orientation=name,
            alternating_scores=candidates,
            confirmation_margin=candidates[name][1] - second,
        )
        print(
            s,
            {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in stats.items()
                if not isinstance(v, list)
            },
        )
        report[s] = stats
    np.savez(
        OUT / "registration.npz",
        support=support,
        alignment=alignment,
        strength=strength,
        **profiles,
    )
    (OUT / "registration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
