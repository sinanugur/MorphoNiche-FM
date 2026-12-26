"""Read the two cohort summaries and compare them with a private rerun."""

import csv
import math
from pathlib import Path

TABLE = Path(__file__).with_name("benchmark.csv")
COHORTS = {"CAMEO": (4, 3584), "GSE311609": (13, 6601)}
METHODS = ("genes", "image", "fixed", "half", "uncertainty")
FIELDS = [
    "cohort",
    "patients",
    "niches",
    "method",
    "mae",
    "bias",
    "rho",
    "weight",
    "gain",
    "ci_low",
    "ci_high",
    "improved",
]


def read_table(path=TABLE):
    with path.open() as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected benchmark columns")
        rows = list(reader)
    results = {}
    for row in rows:
        cohort, method = row["cohort"], row["method"]
        if cohort not in COHORTS or method not in METHODS or None in row:
            raise ValueError("Unexpected benchmark record")
        if (int(row["patients"]), int(row["niches"])) != COHORTS[cohort]:
            raise ValueError("Incorrect cohort size")
        fields = FIELDS[4:]
        if cohort == "CAMEO":
            if any(row[k] for k in fields[-3:]):
                raise ValueError("Unexpected development bootstrap")
            fields = fields[:-3]
        values = {k: float(row[k]) for k in fields}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Invalid benchmark value")
        if (
            values["mae"] <= 0
            or abs(values["rho"]) > 1
            or not 0 <= values["weight"] <= 1
        ):
            raise ValueError("Invalid metric range")
        if cohort == "GSE311609" and (
            not 0 <= int(row["improved"]) <= 13
            or not values["ci_low"] <= values["gain"] <= values["ci_high"]
        ):
            raise ValueError("Check improvement counts and intervals")
        results[cohort, method] = values
    if len(results) != len(rows) or len(results) != len(METHODS) * len(COHORTS):
        raise ValueError("Missing or duplicate benchmark rows")
    for (cohort, method), metrics in results.items():
        delta = results[cohort, "genes"]["mae"] - metrics["mae"]
        if abs(delta - metrics["gain"]) > 2e-10:
            raise ValueError(f"Inconsistent MAE gain for {cohort} {method}")
    return results


def changes():
    scores = read_table()
    return {
        c: -100 * scores[c, "fixed"]["gain"] / scores[c, "genes"]["mae"]
        for c in COHORTS
    }


def compare(folder, tolerance=1e-6):
    """Report numerical drift explicitly, including every secondary method."""
    expected = read_table()
    errors = []
    for cohort, phase in zip(COHORTS, (5, 6), strict=True):
        with (folder / f"phase{phase}_summary.csv").open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r.get("patient", "all") == "all" and r["method"] in METHODS
            ]
        if sorted(r["method"] for r in rows) != sorted(METHODS):
            raise ValueError("Check method coverage")
        ref = next(float(r["mae"]) for r in rows if r["method"] == "genes")
        for r in rows:
            key = cohort, r["method"]
            if phase == 5:
                r.update(rho=r["spearman"], gain=ref - float(r["mae"]))
            elif int(r["patients"]) != COHORTS[cohort][0]:
                raise ValueError("External patient count changed")
            for field, target in expected[key].items():
                value = float(r[field])
                if not math.isclose(value, target, rel_tol=0, abs_tol=tolerance):
                    errors.append(
                        f"{cohort} {key[1]} {field} = {value}, expected {target}"
                    )
    if errors:
        raise ValueError("\n".join(errors))
    print("All ten cohort and method summaries match within", tolerance)
