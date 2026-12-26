"""Blinded section eligibility, prior to constructing niches or extracting outcomes."""

import csv

import numpy as np
from scipy.spatial import cKDTree

from morphoniche.external.download import OUT
from morphoniche.external.images import CACHE, INDEX, PIX, Scan
from morphoniche.external.provenance import metadata, save_csv
from morphoniche.external.register import NDPI, signal_he, trans


def project(M, xy, anchors):
    dist, idx = cKDTree(anchors[:, :2]).query(xy, k=3)
    w = 1 / (dist + 2.0) ** 2
    delta = (w[:, :, None] * anchors[idx, 2:4]).sum(1) / w.sum(1)[:, None]
    return trans(M, xy + delta), dist[:, 0]


def maps(k):
    M = np.load(CACHE / f"{k}_affine.npz")["M"]
    rec = np.load(CACHE / f"{k}_matches.npy")
    good = rec[(rec[:, 4] >= 0.25) & (np.abs(rec[:, 2:4]).max(1) < 41)]
    return M, rec, good


def verify(k):
    r = INDEX[k]
    M, rec, good = maps(k)
    nd = k in NDPI
    report = {
        "patient": r["patient"],
        "section": k,
        "format": "NDPI" if nd else "CZI",
        "tiles": len(rec),
        "median_cc": np.median(rec[:, 4]),
        "supported": len(good),
        "support_fraction": len(good) / len(rec),
        "flow_supported": "",
        "validation_n": 0,
        "median_um": "",
        "p90_um": "",
        "centroids": 0,
        "central_stain": "",
        "shifted_stain": "",
        "accepted": 0,
        "reason": "insufficient matched tiles",
    }
    if nd:
        flow = np.load(CACHE / f"{k}_residual.npy")
        report["flow_supported"] = int((flow[:, 4] >= 0.25).sum())
    if len(good) < max(30, len(rec) * 0.25):
        return report
    # Reserve alternating tiles for checking residual interpolation, after global affine fitting.
    first = (np.floor(good[:, 0] / 144) + np.floor(good[:, 1] / 144)) % 2 == 0
    errors = []
    for group in [first, ~first]:
        q = good[group]
        guess, distance = project(M, q[:, :2], good[~group])
        observed = trans(M, q[:, :2] + q[:, 2:4])
        errors.extend(np.linalg.norm(guess - observed, axis=1)[distance < 300] * PIX)
    if len(errors) < 30:
        return report
    md, p90 = np.percentile(errors, [50, 90])
    # Cell centroids were not used in fitting. Compare nuclear stain against 10.2 µm shifts.
    xy = metadata(r).iloc[:, 1:].to_numpy() / PIX
    pos, dist = project(M, xy, good)
    he = signal_he(k, Scan(r).overview())
    keep = (
        (dist <= 100)
        & (pos.min(1) > 8)
        & (pos[:, 0] < he.shape[1] - 8)
        & (pos[:, 1] < he.shape[0] - 8)
    )
    x, y = np.rint(pos[keep]).astype(int).T
    v = he[y, x].mean()
    ctrl = np.mean(
        [he[y + dy, x + dx].mean() for dx, dy in [(0, 6), (6, 0), (0, -6), (-6, 0)]]
    )
    accept = md <= 3.4 and p90 <= 6.8 and len(x) >= 500 and v > ctrl
    report.update(
        validation_n=len(errors),
        median_um=md,
        p90_um=p90,
        centroids=len(x),
        central_stain=v,
        shifted_stain=ctrl,
        accepted=int(accept),
        reason="pass" if accept else "residual or centroid check failed",
    )
    return report


def eligible():
    with (OUT / "phase6_registration.csv").open() as f:
        return [r["section"] for r in csv.DictReader(f) if r["accepted"] == "1"]


if __name__ == "__main__":
    with (OUT / "phase6_provenance.csv").open() as f:
        check = list(csv.DictReader(f))
        assert len(check) == 19 and all(
            int(r["max_source_matches"]) == 0 for r in check
        )
    records = []
    for k in INDEX:
        row = verify(k)
        records.append(row)
        print(
            k,
            row["reason"],
            row["supported"],
            row["p90_um"],
            row["central_stain"],
            row["shifted_stain"],
            flush=True,
        )
    save_csv("phase6_registration.csv", records)
