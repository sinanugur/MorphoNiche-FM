"""Register the focused nuclear stain to H&E. All coordinates in 1.7 µm pixels."""

import sys

from morphoniche.external.images import CACHE, INDEX, Scan, cv, np, nuclear


def trans(M, xy):
    return np.asarray(xy) @ M[:, :2].T + M[:, 2]


def down(a, n):
    return cv.resize(a, (a.shape[1] // n, a.shape[0] // n), interpolation=cv.INTER_AREA)


def stain(a):
    # Red absorption distinguishes nuclei from pink stroma. Suppress gray background.
    b, _, r = cv.split(a)
    return np.clip((235.0 - r.astype("f")) + 0.85 * (b.astype("f") - r), 0, 250).astype(
        "uint8"
    )


def coarse(d, h):
    step = 24
    src = down(d, step).astype("f")
    dst = down(h, step).astype("f")

    def signal(a, lo, hi):
        f = np.clip((a - lo) / (hi - lo), 0, 1)
        return f + 1.5 * (f - cv.GaussianBlur(f, (0, 0), 2.5))

    x = signal(np.log1p(src), 2.5, 6.5)
    y = signal(dst, 32, 166)
    r = int(np.ceil(np.hypot(*x.shape) / 2)) + 3
    dst = cv.copyMakeBorder(y, r, r, r, r, cv.BORDER_CONSTANT)

    def attempt(angle, flip, scale):
        M = cv.getRotationMatrix2D((0, 0), angle, scale)
        M[:, 0] *= flip
        M[:, 2] = r - M[:, :2] @ (np.array(x.shape[::-1]) / 2)
        a = cv.warpAffine(x, M, (2 * r, 2 * r))
        # normalized match with zero padding for sections at the edge of a scan
        field = cv.matchTemplate(dst, a, cv.TM_CCORR_NORMED)
        _, v, _, xy = cv.minMaxLoc(field)
        M[:, 2] += np.array(xy) - r
        M[:, 2] *= step
        return v, angle, flip, scale, M

    pool = [attempt(i, f, 1.0) for f in [1, -1] for i in range(0, 360, 5)]
    best = max(pool, key=lambda x: x[0])
    _, i, f, _, _ = best
    fine = [attempt(i + j, f, s) for j in range(-4, 5) for s in [0.97, 1.0, 1.03]]
    return max(fine, key=lambda x: x[0])


def contrast(image):
    x = image.astype("f")
    return (x - cv.GaussianBlur(x, (0, 0), 4)) / (cv.GaussianBlur(x, (0, 0), 6) + 20)


def warp(a, M, shape):
    return cv.warpAffine(a, M, shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)


def matches(d, h, M, block, margin, step, stride, valid=False):
    # Independently locate each nuclear template inside an affine-aligned H&E window.
    a = warp(h, M, d.shape)
    a = contrast(down(a, step))
    b = contrast(np.log1p(down(d, step).astype("f")) * 15)
    N = block // step // 2
    m = margin // step
    a = cv.copyMakeBorder(a, m, m, m, m, cv.BORDER_CONSTANT)
    records = []
    for y in range(N, b.shape[0] - N, stride // step):
        for x in range(N, b.shape[1] - N, stride // step):
            k = b[y - N : y + N, x - N : x + N]
            if np.std(k) < 0.038:
                continue
            sl = a[y - N : y + N + 2 * m, x - N : x + N + 2 * m]
            mat = cv.matchTemplate(sl, k, cv.TM_CCOEFF_NORMED)
            _, v, _, xy = cv.minMaxLoc(mat)
            delta = (np.array(xy) - m) * step
            records.append([x * step, y * step, *delta, v])
    return np.array(records).reshape(-1, 5)


NDPI = {
    "B4": (0, 0.5),
    "B1_2": (0.5, 1),
    "B2": (0.305, 0.63),
    "B3": (0.63, 1),
    "B1_1": (0, 0.305),
}


def signal_he(k, h):
    if k in NDPI:
        return cv.addWeighted(255 - h[:, :, 2], 0.8, 255 - h[:, :, 1], 0.2, 0)
    return stain(h)


def register(k):
    r = INDEX[k]
    d = nuclear(r)
    h = Scan(r).overview()
    he = signal_he(k, h)
    template = he
    if k in NDPI:
        # Pale NDPI sections are isolated using manually checked empty gutters.
        x0, x1 = NDPI[k]
        template = 255 - h[:, :, 1]
        template[:, : int(x0 * h.shape[1])] = 0
        template[:, int(x1 * h.shape[1]) :] = 0
    v, i, f, s, M = coarse(d, template)
    print(k, "coarse", round(v, 3), i, f, s, flush=True)
    for b, m, t, st in [(640, 288, 4, 400), (432, 112, 2, 312), (224, 56, 1, 224)]:
        rec = matches(d, he, M, b, m, t, st)
        pts = rec[rec[:, 4] > 0.115]
        if len(pts) < 5:
            continue
        fit, inl = cv.estimateAffine2D(
            pts[:, :2].copy(),
            trans(M, pts[:, :2] + pts[:, 2:4]),
            ransacReprojThreshold=m * 0.32,
            maxIters=4000,
        )
        if fit is None or inl.sum() < 5:
            continue
        if not np.all(np.abs(np.linalg.svd(fit[:, :2], compute_uv=False) - 1) < 0.15):
            continue
        M = fit
        print(
            k,
            b,
            "inliers",
            inl.sum(),
            len(rec),
            "cc",
            np.round(np.percentile(rec[:, 4], [25, 50, 90]), 3),
            "median shift",
            np.round(np.median(pts[:, 2:4], axis=0), 1),
            flush=True,
        )
    np.savez(CACHE / f"{k}_affine.npz", M=M, coarse=v)
    rec = matches(d, he, M, 144, 42, 1, 144)
    print(
        k,
        "final",
        len(rec),
        "cc",
        np.round(np.percentile(rec[:, 4], [25, 50, 90]), 3),
        "good",
        sum(rec[:, 4] > 0.2),
        "det",
        np.linalg.det(M[:, :2]),
        flush=True,
    )
    np.save(CACHE / f"{k}_matches.npy", rec)


if __name__ == "__main__":
    for k in sys.argv[1:] or list(INDEX):
        register(k)
