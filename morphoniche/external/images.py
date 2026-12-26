"""Read public morphology at calibrated scales without expression or annotations."""

import gzip
import os
import shutil

import cv2 as cv
import numpy as np
import openslide
import tifffile
from aicspylibczi import CziFile

from morphoniche.external.download import DATA, RAW, ROWS, focus

cv.setNumThreads(1)
PIX = 1.7
CACHE = DATA / "registration"
INDEX = {r["section"]: r for r in ROWS}


def unpack(url):
    file = RAW / url.split("/")[-1]
    if file.suffix != ".gz":
        return file
    dst = file.with_suffix("")
    if not dst.exists():
        with gzip.open(file, "rb") as a, open(str(dst) + ".tmp", "wb") as b:
            shutil.copyfileobj(a, b, 1 << 20)
        os.replace(str(dst) + ".tmp", dst)
    return dst


class Scan:
    def __init__(self, r):
        self.path = unpack(r["he"])
        self.czi = self.path.suffix == ".czi"
        if self.czi:
            self.h = CziFile(self.path)
            b = self.h.get_mosaic_bounding_box()
            self.x, self.y, self.w, self.hgt = b.x, b.y, b.w, b.h
            self.pitch = (
                float(self.h.meta.find(".//Scaling/Items/Distance[@Id='X']/Value").text)
                * 1e6
            )
        else:
            self.h = openslide.OpenSlide(self.path)
            self.pitch = float(self.h.properties["openslide.mpp-x"])
            self.x = self.y = 0
            self.w, self.hgt = self.h.dimensions

    def read(self, rect, scale):
        x, y, w, h = map(int, rect)
        if self.czi:
            return self.h.read_mosaic(
                region=(x + self.x, y + self.y, w, h),
                scale_factor=1 / scale,
                C=0,
                background_color=(1.0, 1.0, 1.0),
            ).squeeze()
        level = int(np.log2(scale))
        data = np.asarray(self.h.read_region((x, y), level, (w // scale, h // scale)))
        im = cv.cvtColor(data, cv.COLOR_RGBA2BGR)
        im[data[:, :, 3] == 0] = 255
        return im

    def overview(self):
        path = CACHE / (self.path.name + ".png")
        if not path.exists():
            s = 16 if self.czi else 4
            raw = self.read((0, 0, self.w, self.hgt), s)
            shape = (
                round(self.w * self.pitch / PIX),
                round(self.hgt * self.pitch / PIX),
            )
            assert cv.imwrite(
                str(path), cv.resize(raw, shape, interpolation=cv.INTER_AREA)
            )
        return cv.imread(str(path))


def nuclear(r):
    path = CACHE / (r["section"] + ".png")
    if not path.exists():
        with tifffile.TiffFile(unpack(focus(r))) as t:
            assert 'PhysicalSizeX="0.2125"' in t.ome_metadata
            d = t.series[0].levels[3].asarray(maxworkers=1).squeeze()
            assert d.ndim == 2
        assert cv.imwrite(str(path), d)
    return cv.imread(str(path), cv.IMREAD_UNCHANGED)


def thumb(im, w=700):
    return cv.resize(
        im, (w, round(w * len(im) / im.shape[1])), interpolation=cv.INTER_AREA
    )


def prepare(sections):
    for k in sections:
        r = INDEX[k]
        h = Scan(r)
        a = h.overview()
        d = nuclear(r)
        print(k, a.shape, h.pitch, d.shape, np.percentile(d[::5, ::5], [50, 95, 99.9]))
        cv.imwrite(str(CACHE / (k + "_he.jpg")), thumb(a, 950))
        cv.imwrite(
            str(CACHE / (k + "_d.jpg")),
            thumb(
                cv.convertScaleAbs(
                    d, alpha=200 / max(1, np.percentile(d[::5, ::5], 99.7))
                ),
                490,
            ),
        )


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    import sys

    prepare(sys.argv[1:] or list(INDEX))
