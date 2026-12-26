"""Small CPU tests of cross-fitting and learned score fusion. Needs CPU Torch."""

import unittest

import numpy as np

from morphoniche.gates import (
    SETTINGS,
    anchor,
    balanced,
    crossfit,
    fit_gate,
    fuse,
    gate_weights,
    gene_paths,
    predict,
)
from morphoniche.ridge import PATIENTS, split_indices


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(237)
        self.p = np.repeat(PATIENTS, [14, 9, 12, 16])

    def test_double_holdout(self):
        paths = {}
        for number, (key, mask) in enumerate(split_indices(self.p)):
            paths[key] = np.where(mask, np.nan, number).astype(float)[None, :]
        for outer in PATIENTS:
            out = crossfit(paths, self.p, outer)
            for p in PATIENTS:
                used = list(paths)[int(out[0, np.flatnonzero(self.p == p)[0]])]
                self.assertFalse({outer, p} & set(used))
                self.assertEqual(len(used), 3 if p == outer else 2)

    def test_no_outer_leakage(self):
        x = self.rng.random((len(self.p), 280))
        y = self.rng.normal(size=len(self.p))
        images = {
            key: np.where(
                mask, np.nan, self.rng.normal(size=(len(SETTINGS), len(self.p)))
            )
            for key, mask in split_indices(self.p)
        }

        def train():
            genes = gene_paths(self.p, x, [47, 48, 266], y)
            return fuse(self.p, self.p, y, "P3", genes, images, "cpu")

        params1, theta1, g1, u1, _ = train()
        idx = self.p == "P3"
        y[idx] += 500
        params2, theta2, g2, u2, _ = train()
        self.assertEqual(params1, params2)
        np.testing.assert_equal(g1, g2)
        np.testing.assert_equal(u1, u2)
        x[idx] *= 50
        for v in images.values():
            v[:, idx] += 10
        params3, theta3, g3, u3, _ = train()
        self.assertEqual(params1, params3)
        for k in theta1:
            np.testing.assert_equal(theta1[k], theta2[k])
            np.testing.assert_allclose(theta1[k], theta3[k], atol=1e-6)
        for method, output, weights in predict(params3, theta3, g3, u3, self.p[idx]):
            self.assertTrue(np.isfinite(output).all())
            self.assertTrue(((0 <= weights) & (weights <= 1)).all())
            if method == "global":
                np.testing.assert_allclose(weights.std(1), 0, atol=1e-8)

    def test_patient_weights_and_slide_means(self):
        w = balanced(self.p)
        a, b = self.rng.normal(size=(2, 7, len(w)))
        adjusted = anchor(a, b, self.p)
        for p in PATIENTS:
            ii = self.p == p
            self.assertAlmostEqual(w[ii].sum(), 0.25)
            np.testing.assert_allclose(
                adjusted[:, ii].mean(1), a[:, ii].mean(1), atol=1e-12
            )

    def test_gate_can_choose_locally(self):
        x = np.linspace(-1, 1, 100)[None, :]
        u = x + 1
        y = np.where(x[0] < 0, x[0], u[0])
        w = np.full_like(y, 1 / len(y))
        losses = []
        for constant in (True, False):
            theta = fit_gate(x, u, y, w, "cpu", constant)
            fitted = x + gate_weights(theta, x, u) * (u - x)
            losses.append(abs(fitted - y).mean())
        self.assertLess(losses[1], losses[0] * 0.6)


if __name__ == "__main__":
    unittest.main()
