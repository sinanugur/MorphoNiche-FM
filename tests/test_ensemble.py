import unittest

import numpy as np

from morphoniche.blend import weights
from morphoniche.ensemble import correlation, evaluate, scale_for
from morphoniche.ridge import PATIENTS, split_indices


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(541)
        self.patient = np.repeat(PATIENTS, [8, 12, 16, 20])
        self.test = self.patient == "P3"
        self.models = {
            key: np.where(mask, np.nan, self.rng.normal(size=(3, len(mask))))
            for key, mask in split_indices(self.patient)
        }

    def test_scale_only_uses_inner_holdouts(self):
        scale = scale_for(self.patient, "P3", self.models)
        for key, x in self.models.items():
            if "P3" in key or len(key) == 3:
                x[:] = np.nan
            x[:, self.test] = 1000
        self.assertEqual(scale_for(self.patient, "P3", self.models), scale)

    def test_weight_invariance_to_labels(self):
        y = self.rng.normal(size=len(self.patient))
        g = [(17, self.rng.normal(size=self.test.sum()))]

        def examine():
            return evaluate(self.patient, self.patient, y, "P3", self.models, g)[1]

        before = examine()
        y[self.test] += 100
        after = examine()
        for a, b in zip(before, after, strict=True):
            self.assertEqual(a["weight"], b["weight"])
            self.assertNotEqual(a["mae"], b["mae"])

    def test_monotonicity_and_controls(self):
        g = np.zeros(4)
        w = weights(g, g + 1, np.array([0, 1, 2, 3]), 1)
        np.testing.assert_allclose(w["uncertainty"], [0.1, 0.05, 0.02, 0.01])
        np.testing.assert_allclose(w["matched"], w["uncertainty"].mean())
        np.testing.assert_allclose(w["uncertainty_disagreement"], w["uncertainty"] / 2)

    def test_invalid_scale(self):
        for x in self.models.values():
            x[:] = 1
        with self.assertRaises(ValueError):
            scale_for(self.patient, "P3", self.models)

    def test_roundoff_does_not_break_ties(self):
        a = np.array([0.0, 1.0, 1.0, 2.0])
        b = a.copy()
        b[1] = np.nextafter(1.0, 2.0)
        self.assertAlmostEqual(correlation(a, b), 1.0)


if __name__ == "__main__":
    unittest.main()
