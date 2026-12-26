"""Keep the complete analysis under one user-selected working directory."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("MORPHONICHE_WORK", ".work")).expanduser().resolve()
DATA = ROOT / "data"
OUT = ROOT / "results"


def initialize():
    for folder in (DATA, OUT, ROOT / "models"):
        folder.mkdir(parents=True, exist_ok=True)
    path = ROOT / "PHASE6_PROTOCOL.md"
    protocol = Path(__file__).with_name("protocol.txt").read_bytes()
    if path.exists():
        if path.read_bytes() != protocol:
            raise ValueError(
                "Different external protocol. Choose a new work directory."
            )
    else:
        path.write_bytes(protocol)
