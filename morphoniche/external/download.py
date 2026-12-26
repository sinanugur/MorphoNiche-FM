"""Fetch just the breast Xenium files needed for validation from GSE311609."""

import csv
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

from morphoniche.paths import ROOT as WORK

ROOT = WORK
DATA = ROOT / "data/GSE311609"
RAW = DATA / "breast"
OUT = ROOT / "results"


def inventory():
    manifest = OUT / "phase5_gse311609.csv"
    if not manifest.exists():
        return [], {}
    with manifest.open() as fh:
        rows = list(csv.DictReader(fh))
    with (DATA / "filelist.txt").open() as fh:
        sizes = {
            r[1]: int(r[3]) for r in csv.reader(fh, delimiter="\t") if r[0] == "File"
        }
    return rows, sizes


ROWS, SIZES = inventory()


def focus(r):
    return r["cells"].replace("cells.parquet.gz", "morphology_focus.ome.tif.gz")


def fetch(url):
    assert (
        url.startswith("https://ftp.ncbi.nlm.nih.gov/geo/") and "breast_breast_" in url
    )
    dst = RAW / url.split("/")[-1]
    tmp = dst.with_suffix(dst.suffix + ".part")
    size = SIZES.get(dst.name)
    if not dst.exists():
        cmd = [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "--speed-time",
            "50",
            "--speed-limit",
            "1000",
            "-C",
            "-",
            "-o",
            str(tmp),
            "-w",
            "%{size_download}",
            url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(str(dst) + result.stderr)
        if size and tmp.stat().st_size != size:
            raise ValueError(dst)
        os.replace(tmp, dst)
    if size and dst.stat().st_size != size:
        raise ValueError(dst)
    with dst.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(dst.name, dst.stat().st_size, sha[:10], flush=True)
    return {"url": url, "bytes": dst.stat().st_size, "sha256": sha}


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    priority = ["B4", "B12", "B1_2", "B16"]
    rows = sorted(
        ROWS,
        key=lambda r: priority.index(r["section"]) if r["section"] in priority else 5,
    )
    queue = [rows[0]["he"], rows[1]["he"], focus(rows[0]), focus(rows[1])]
    queue += (
        [r["cells"] for r in rows]
        + [focus(r) for r in rows[:4]]
        + [r["he"] for r in rows]
        + [r["source"] for r in rows]
        + [focus(r) for r in rows]
    )
    urls = list(dict.fromkeys(queue))
    assert len(urls) == 65
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(fetch, u) for u in urls]
    records = [t.result() for t in tasks]
    with (OUT / "phase6_downloads.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
