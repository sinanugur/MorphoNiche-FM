"""Fetch public DINOv2 Small safetensors without executing any Hub code."""

import hashlib
import shutil
import urllib.request

from morphoniche.paths import ROOT as WORK

REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
MODEL = WORK / "models" / REVISION


def validate():
    with (MODEL / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong DINOv2 weights")


if __name__ == "__main__":
    MODEL.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "config.json", "preprocessor_config.json"):
        dest = MODEL / name
        if not dest.exists():
            url = f"https://huggingface.co/facebook/dinov2-small/resolve/{REVISION}/{name}"
            part = dest.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=45) as r, part.open("wb") as f:
                shutil.copyfileobj(r, f)
            part.rename(dest)
    validate()
    print("Verified", REVISION)
    print((MODEL / "preprocessor_config.json").read_text())
