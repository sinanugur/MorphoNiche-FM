"""Build a patient/section manifest for the matching breast arm of GSE311609."""

import re
from urllib.request import urlopen

from morphoniche.paths import ROOT
from morphoniche.ridge import save

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples"

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311609/suppl/"
DATA = ROOT / "data/GSE311609"


def metadata(file, remote):
    path = DATA / file
    if not path.exists():
        with urlopen(BASE + remote, timeout=10) as response:
            raw = response.read(200001)
        if len(raw) > 200000:
            raise ValueError("Unexpected metadata size")
        path.write_bytes(raw)
    return path.read_text()


def inspect(first, last):
    DATA.mkdir(exist_ok=True)
    listing = metadata("filelist.txt", "filelist.txt")
    index = metadata("index.html", "")
    descriptions = metadata("README.txt", "GSE311609_README.txt")
    he = re.findall(r'href="(GSE311609_hne_breast_[^"]+)"', index)
    assert len(he) == 8
    rows = []
    for line in listing.splitlines():
        if "breast_breast_" not in line or "_cell_feature_matrix.h5" not in line:
            continue
        _, name, _, _, _ = line.split("\t")
        gsm, _, _, patient, sample = name.removesuffix("_cell_feature_matrix.h5").split(
            "_", 4
        )
        if not first <= int(gsm[-2:]) <= last:
            continue
        tag = f"breast_breast_{patient}_{sample}"
        (image,) = [s for s in he if tag + "." in s or tag + "_breast_" in s]
        assert image.removesuffix(".gz") in descriptions
        url = f"{GEO}/{gsm[:-3]}nnn/{gsm}/suppl/"
        cells = f"{gsm}_{tag}_cells.parquet.gz"
        assert cells in listing
        rows.append(
            {
                "patient": patient,
                "section": sample,
                "dataset": gsm,
                "source": url + name,
                "cells": url + cells,
                "he": BASE + image,
            }
        )
    if (first, last) == (56, 74):
        assert len(rows) == 19 and len({r["patient"] for r in rows}) == 17
        assert len({r["he"] for r in rows}) == 8
        save("phase5_gse311609.csv", rows)


if __name__ == "__main__":
    inspect(56, 74)
