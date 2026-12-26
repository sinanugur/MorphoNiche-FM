"""Run each analysis step in a fresh interpreter."""

import argparse
import os
import subprocess
import sys

from morphoniche.paths import OUT, ROOT, initialize
from morphoniche.report import changes, compare

STAGES = {
    "prepare": (
        "cameo.audit",
        "cameo.references",
        "cameo.match",
        "cameo.matrices",
        "cameo.order",
        "cameo.sample",
        "cameo.images",
        "cameo.registration",
    ),
    "weights": ("vision.weights",),
    "smoke": ("vision.encoder",),
    "baseline": ("ridge",),
    "sweep": ("sweep",),
    "train": tuple(
        f"vision.repeat {step}" for step in ("probe", "baseline", "confirm", "ensemble")
    ),
    "development": ("ensemble",),
    "geo": ("external.manifest", "external.download", "external.provenance"),
    "register": (
        "external.images",
        "external.register",
        "external.ndpi",
        "external.qc",
    ),
    "niches": (
        "external.niches plan",
        "external.niches extract",
        "external.check_patches",
    ),
    "transfer": ("vision.transfer train", "vision.transfer predict", "vision.reload"),
    "score": ("external.score", "external.check_scores"),
}


def run(stage):
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run with assertions enabled")
    initialize()
    env = dict(
        os.environ,
        MORPHONICHE_WORK=str(ROOT),
        PYTHONHASHSEED="3481",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        ARROW_NUM_THREADS="1",
        OMP_NUM_THREADS="4" if stage == "train" else "1",
    )
    for step in STAGES[stage]:
        module, *args = step.split()
        print("Running", step, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", f"morphoniche.{module}", *args],
            check=True,
            env=env,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("demo", "verify", "compare", "run"))
    parser.add_argument("stage", nargs="?", choices=STAGES)
    args = parser.parse_args()
    if (args.command == "run") != bool(args.stage):
        parser.error("Only run requires an analysis stage")
    if args.command == "run":
        run(args.stage)
    elif args.command == "demo":
        from morphoniche.demo import main as demo

        demo()
    elif args.command == "compare":
        compare(OUT)
    else:
        print("Published aggregates | change in MAE with 10% H&E")
        for cohort, delta in changes().items():
            print(f"{cohort:10} {delta:+.2f}%")


if __name__ == "__main__":
    main()
