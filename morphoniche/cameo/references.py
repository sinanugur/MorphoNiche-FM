"""Fetch only pinned public source matrices for checking the CAMEO columns."""

import hashlib
from urllib.request import urlopen

from morphoniche.paths import ROOT as WORK

ROOT = WORK / "data/reference"
JANESICK = (
    "Shaow/humanbreast_xenium_janesick/resolve/e93f66fc2f7b0fa15fcd177c2acc6062e07f5722"
)
FILES = [
    (
        JANESICK,
        "Sample1_replicate1/cell_feature_matrix.h5",
        "681e1c1dfce0e517aa63a43dcdbe25df3de81498a3684f4168c9a8e166a48404",
    ),
    (
        JANESICK,
        "Sample1_replicate1/cells.csv.gz",
        "8fc6f2b4c000c42ca97a1bb904a8d7608b33fa69ff86b1be0291016acbc2649c",
    ),
    (
        JANESICK,
        "Sample1_replicate2/cell_feature_matrix.h5",
        "691735ef59894aed7e3690cd529bc25fce93033af3c089c00f3a352b34dda9a8",
    ),
    (
        JANESICK,
        "Sample1_replicate2/cells.csv.gz",
        "0b35c9c1afc1da17fd862d84a94f1f741e1e7d79e11ddca3871f0c98bf32f102",
    ),
]


def fetch(repo, key, expected):
    dest = ROOT / key
    dest.parent.mkdir(exist_ok=True, parents=True)
    path = dest if dest.exists() else dest.with_suffix(dest.suffix + ".part")
    if path != dest:
        with (
            urlopen(f"https://huggingface.co/datasets/{repo}/{key}", timeout=45) as r,
            path.open("wb") as f,
        ):
            while chunk := r.read(1 << 20):
                f.write(chunk)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {key}")
    if path != dest:
        path.rename(dest)
    print("Verified", key, flush=True)


if __name__ == "__main__":
    for entry in FILES:
        fetch(*entry)
