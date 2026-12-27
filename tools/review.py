"""Audit the Git index. Only the explicitly reviewed file types may ship."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from morphoniche.report import read_table

# Exact crops of the public 10x IDC slide, independently checked in verify_gallery.py.
GALLERY = {
    "docs/he-a.png": "13d22a2faffacbe49c1e99b87379d9aa202a134fc6ca2a6d54fe6c630968565c",
    "docs/he-b.png": "b02894f3f60e36bc83f9a2eb359bac2fe73455d9f4d6e5edd9adfa6dc080e966",
    "docs/he-c.png": "55e8ccb1a3a99244be8973adf6f1fb1585596b38238352313fef74563ba8d763",
}

FILES = {
    *GALLERY,
    ".gitattributes",
    ".gitignore",
    ".github/workflows/tests.yml",
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "docs/model-card.md",
    "docs/study.md",
    "docs/reproduce.md",
    "docs/transfer.svg",
    "morphoniche/benchmark.csv",
    "morphoniche/protocol.txt",
    "morphoniche/cameo/sources.json",
    "notebooks/calibration.ipynb",
    "tools/draw.py",
    "tools/review.py",
    "tools/verify_gallery.py",
}
SOURCE = re.compile(
    r"(?:morphoniche/(?:(?:vision|external|cameo)/)?[a-z_]+|tests/test_[a-z_]+)\.py"
)
PRIVATE = re.compile(
    r"(?<![\w/])/(?:home|Users|cluster|projects|scratch|mnt|tmp|fp|work|opt|var|usr)/"
    r"|[A-Za-z]:\\(?:Users|Documents)\\|(?:^|\s)~[/\\]|file[:]/[/]"
    r"|[\w.-]+@[\w.-]+\.[a-z]{2,}|(?:gh[pousr]|hf)_[A-Za-z0-9]{20,}"
    r"|github_pat_[\w]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|(?:token|password|api_key)\s*[:=]\s*['\"][^'\"]{6,}"
    r"|#S[B]ATCH|\bSLURM_[A-Z_]+|data:[\w/+.-]+;base64,",
    re.IGNORECASE | re.MULTILINE,
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def inspect(name, raw):
    if name in GALLERY:
        if hashlib.sha256(raw).hexdigest() != GALLERY[name]:
            raise ValueError(f"Unverified gallery image {name}")
        return
    if name not in FILES and not SOURCE.fullmatch(name):
        raise ValueError(f"Unreviewed path {name}")
    if len(raw) > 65536 or b"\x00" in raw:
        raise ValueError(f"Oversize or binary file {name}")
    text = raw.decode("utf-8")
    if PRIVATE.search(text):
        raise ValueError(f"Check local paths, credentials or identifiers in {name}")
    if name.endswith(".ipynb"):
        nb = json.loads(text)
        if set(nb) != {"cells", "metadata", "nbformat", "nbformat_minor"} or nb[
            "metadata"
        ] != {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        }:
            raise ValueError("Unexpected notebook metadata")
        for c in nb["cells"]:
            if (
                c["metadata"]
                or c.get("outputs")
                or c.get("execution_count") is not None
                or "attachments" in c
            ):
                raise ValueError("Remove notebook outputs, attachments and metadata")
    if name.endswith(".svg"):
        for node in ElementTree.fromstring(text).iter():
            if node.tag.split("}")[-1] not in {
                "svg",
                "g",
                "text",
                "path",
                "title",
                "desc",
                "rect",
                "circle",
            }:
                raise ValueError("Unexpected graphics element")
            if any(k.endswith("href") or k.startswith("on") for k in node.attrib):
                raise ValueError("Unexpected link or event handler")
    if name == "README.md" and re.findall(r"!\[[^\]]*\]\(([^)]+\.png)\)", text) != list(
        GALLERY
    ):
        raise ValueError("Check README gallery paths and field order")
    if name.endswith(".md"):
        for dest in re.findall(r"\]\(([^)]+)\)", text):
            if dest.startswith("https://"):
                continue
            path = ((ROOT / name).parent / dest.split("#")[0]).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                raise ValueError(f"Broken local link in {name}")
    if name.endswith("sources.json"):
        for files in json.loads(text).values():
            for ref in files.values():
                if set(ref) != {"entry", "sha256", "url", "size"} or not ref[
                    "url"
                ].startswith(
                    (
                        "https://ftp.ncbi.nlm.nih.gov/",
                        "https://s3-us-west-2.amazonaws.com/10x.files/",
                    )
                ):
                    raise ValueError("Unexpected reference file")
    if (
        name.endswith("protocol.txt")
        and hashlib.sha256(raw).hexdigest()
        != "10225c37e4c42985c00a6e2f118aee7c392a161c9687756ede79ce9dfc5b3bc2"
    ):
        raise ValueError("External protocol changed")


def review():
    entries = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        header, path = entry.decode().split("\t", 1)
        mode, oid, stage = header.split()
        if mode != "100644" or stage != "0":
            raise ValueError("Only regular, resolved source files are allowed")
        raw = git("cat-file", "blob", oid)
        inspect(path, raw)
        if (ROOT / path).is_symlink() or (ROOT / path).read_bytes() != raw:
            raise ValueError(f"Review unstaged changes in {path}")
        entries[path] = raw
    if FILES - entries.keys():
        raise ValueError(f"Missing required files {FILES - entries.keys()}")
    read_table()
    print(f"Reviewed {len(entries)} indexed files and ten aggregate scores")
    return entries


if __name__ == "__main__":
    review()
