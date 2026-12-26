"""Offline tests of the external benchmark. No external counts or slides needed."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from morphoniche.external.niches import membership, tissue
from morphoniche.external.provenance import signatures
from morphoniche.external.qc import project
from morphoniche.external.score import aggregate, refit


class ExternalTests(unittest.TestCase):
    def test_independent_patients(self):
        rows = [
            {"patient": p, "gain": g}
            for p, g in zip(["B1", "B1", "B1", "B2"], [1, 2, 3, 0], strict=True)
        ]
        grouped = aggregate(rows, ["patient"], ["gain"])
        self.assertEqual(np.mean([r["gain"] for r in grouped]), 1.0)

    def test_training_statistics(self):
        rng = np.random.default_rng(9)
        src = rng.normal(size=(40, 6))
        y = rng.normal(size=40)
        x = rng.normal(size=(3, 6))
        for idx in (0, 6):
            a = refit(src, x, y, idx)
            b = refit(src, np.vstack([x, x * 100]), y, idx)
            np.testing.assert_allclose(a, b[:3], atol=1e-12)

    def test_partial_cell(self):
        table = pd.DataFrame(
            {
                "cell_id": ["x"] * 5 + ["y"] * 5,
                "vertex_x": [45, 49, 49, 45, 45, 5, 7, 7, 5, 5],
                "vertex_y": [5, 5, 8, 8, 5] * 2,
            }
        )
        with patch("morphoniche.external.niches.metadata", return_value=table):
            names, order, edges = membership({}, np.array([[0, 0], [1, 0]]))
        self.assertEqual(set(names[order[: edges[1]]]), {"x", "y"})
        self.assertEqual(names[order[edges[1] :]].tolist(), ["x"])

    def test_stain(self):
        self.assertEqual(
            tissue(
                np.array(
                    [[[180, 90, 140], [235, 235, 235], [20, 20, 20]]], dtype=np.uint8
                )
            ).tolist(),
            [[True, False, False]],
        )

    def test_rotation(self):
        rng = np.random.default_rng(14)
        xy = rng.uniform(size=(40, 2))
        rot = np.array([[0, 1], [-1, 0]])
        np.testing.assert_equal(signatures(xy), signatures(xy @ rot + 10))
        anchors = np.array([[0, 0, 1, -2], [5, 2, 1, -2], [1, 5, 1, -2]], float)
        pos, _ = project(np.c_[rot, [3, 2]], xy, anchors)
        np.testing.assert_allclose(pos, (xy + [1, -2]) @ rot.T + [3, 2])


if __name__ == "__main__":
    unittest.main()
