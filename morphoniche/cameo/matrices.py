"""Read only per-cell counts and centroids from the public source ZIPs."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from morphoniche.paths import ROOT as WORK

ROOT = WORK / "data/reference"
MANIFEST = Path(__file__).with_name("sources.json")
S3 = "https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/1.0.2"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7780nnn/GSM7780155/suppl/GSM7780155_Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_outs.zip"
sources = {"Sample2": GEO}
for tag in ("IDC", "ILC", "IDC_With_Addon", "ILC_With_Addon"):
    name = "Xenium_V1_FFPE_Human_Breast_" + tag
    sources[tag] = f"{S3}/{name}/{name}_outs.zip"


class Archive(io.RawIOBase):
    """Seekable byte ranges for zipfile, including ZIP64 central directories."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        self.fetch("bytes=-131072")
        self.length = self.start + len(self.buf)

    def fetch(self, region):
        with urlopen(Request(self.url, headers={"Range": region}), timeout=60) as r:
            if r.status != 206:
                raise ValueError("Server did not honor Range")
            self.start = int(r.headers["Content-Range"].split()[1].split("-")[0])
            self.buf = r.read()

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.length)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        end = self.length if n < 0 else min(self.length, self.pos + n)
        if self.pos >= end:
            return b""
        if not (self.start <= self.pos and end <= self.start + len(self.buf)):
            self.fetch(
                f"bytes={self.pos}-{min(self.length, max(end, self.pos + 16777216)) - 1}"
            )
        data = self.buf[self.pos - self.start : end - self.start]
        self.pos += len(data)
        return data


def extract(tag, url, pins):
    folder = ROOT / tag
    folder.mkdir(exist_ok=True, parents=True)
    for key in ("cell_feature_matrix.h5", "cells.csv.gz"):
        pin = pins[key]
        if pin["url"] != url:
            raise ValueError("Unexpected reference URL")
        dest = folder / key
        temp = dest if dest.exists() else folder / (key + ".part")
        if temp != dest:
            with zipfile.ZipFile(Archive(url)) as z:
                entry = z.getinfo(pin["entry"])
                start = entry.header_offset
                z.fp.fetch(f"bytes={start}-{start + entry.compress_size + 1023}")
                with z.open(entry) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
        with temp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pin["sha256"]:
                raise ValueError(f"Unexpected source for {tag}/{key}")
        if temp != dest:
            temp.rename(dest)
        print(tag, key, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    report = json.loads(MANIFEST.read_text())
    for tag, url in sources.items():
        extract(tag, url, report[tag])
