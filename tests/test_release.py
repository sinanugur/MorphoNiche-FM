import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from morphoniche.__main__ import STAGES
from morphoniche.demo import simulate
from morphoniche.report import TABLE, changes, read_table


class ReleaseTests(unittest.TestCase):
    def test_result(self):
        self.assertEqual(
            {k: round(v, 2) for k, v in changes().items()},
            {"CAMEO": -1.37, "GSE311609": 5.53},
        )
        r = read_table()
        self.assertGreater(
            r["GSE311609", "fixed"]["rho"], r["GSE311609", "genes"]["rho"]
        )
        self.assertLess(r["GSE311609", "fixed"]["ci_high"], 0)

    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            temp = Path(d) / "invalid.csv"
            temp.write_text(
                TABLE.read_text() + TABLE.read_text().splitlines()[1] + "\n"
            )
            with self.assertRaises(ValueError):
                read_table(temp)

    def test_offset(self):
        a, b = simulate(), simulate(2.5)
        self.assertEqual(a["genes"], b["genes"])
        self.assertEqual(a["fixed"]["rho"], b["fixed"]["rho"])
        self.assertLess(a["fixed"]["mae"], a["genes"]["mae"])
        self.assertGreater(b["fixed"]["mae"], b["genes"]["mae"])

    def test_stages(self):
        for steps in STAGES.values():
            for step in steps:
                self.assertIsNotNone(
                    importlib.util.find_spec("morphoniche." + step.split()[0])
                )

    def test_notebook(self):
        nb = json.loads(Path("notebooks/calibration.ipynb").read_text())
        scope = {}
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                self.assertEqual(c["outputs"], [])
                self.assertIsNone(c["execution_count"])
                exec("".join(c["source"]), scope)  # noqa: S102 - run the checked-in example

    def test_sampling_input(self):
        with TABLE.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        self.assertTrue(
            all(
                row["method"] != "fixed" or float(row["weight"]) == 0.10 for row in rows
            )
        )
