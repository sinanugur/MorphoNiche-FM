"""Local deformation diagnostics for the NDPI sections. No expression inputs."""

import sys

import cv2 as cv
import numpy as np

from morphoniche.external.images import CACHE, INDEX, Scan, nuclear
from morphoniche.external.register import NDPI, down, matches, signal_he, warp


def norm(a, s=7):
    low = cv.GaussianBlur(a, (0, 0), s)
    diff = a - low
    sd = cv.GaussianBlur(diff**2, (0, 0), s) ** 0.5
    return np.clip(128 + 43 * diff / (sd + 0.12), 0, 255).astype("uint8")


def flow_fit(d, h, M, k):
    he = warp(h, M, d.shape)
    flow = None
    for step, blur in [(8, 1.3), (4, 1.3), (2, 1.0)]:
        src = np.log1p(down(d, step).astype("f") / 50)
        dest = np.log1p(down(he, step).astype("f") / 32)
        a, b = [norm(cv.GaussianBlur(w, (0, 0), blur)) for w in [src, dest]]
        if flow is not None:
            flow = cv.resize(flow, a.shape[::-1]) * 2
        dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        dis.setPatchSize(12)
        dis.setPatchStride(4)
        dis.setGradientDescentIterations(24)
        dis.setVariationalRefinementIterations(4)
        flow = dis.calc(a, b, flow)
        flow = cv.GaussianBlur(flow, (0, 0), 3)
        print(k, "step", step, "max", np.max(abs(flow)) * step, flush=True)
    return flow * 2


def run(k):
    r = INDEX[k]
    d = nuclear(r)
    M = np.load(CACHE / f"{k}_affine.npz")["M"]
    he = signal_he(k, Scan(r).overview())
    flow = flow_fit(d, he, M, k)
    aligned = warp(he, M, d.shape)
    f = cv.resize(flow, d.shape[::-1])
    f[:, :, 0] += np.arange(d.shape[1], dtype="f")
    f[:, :, 1] += np.arange(d.shape[0], dtype="f")[:, None]
    aligned = cv.remap(aligned, f, None, cv.INTER_LINEAR)
    rec = matches(d, aligned, np.eye(2, 3), 144, 42, 1, 144)
    print(
        k,
        len(rec),
        np.round(np.percentile(rec[:, 4], [25, 50, 75, 90, 99]), 3),
        sum(rec[:, 4] > 0.22),
        flush=True,
    )
    np.save(CACHE / f"{k}_flow.npy", flow)
    np.save(CACHE / f"{k}_residual.npy", rec)


if __name__ == "__main__":
    for k in sys.argv[1:] or list(NDPI):
        run(k)
