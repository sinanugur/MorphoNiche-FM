import unittest

import numpy as np
import pyarrow as pa

from morphoniche.cameo.audit import SAMPLES, folds, read_niche
from morphoniche.cameo.match import match
from morphoniche.panels import kernel, panels, predict, ranks, shuffle_within_slides


class PilotTests(unittest.TestCase):
    def test_replicates_never_cross_roles(self):
        tested = []
        for patient, split in folds():
            self.assertEqual(set(split), set(SAMPLES))
            roles = {
                role: {SAMPLES[n]["patient"] for n, r in split.items() if r == role}
                for role in ["train", "val", "test"]
            }
            self.assertEqual(roles["test"], {patient})
            self.assertEqual(len(roles["train"]), 2)
            self.assertEqual(len(roles["val"]), 1)
            self.assertEqual(len(set.union(*roles.values())), 4)
            tested.append(patient)
        self.assertCountEqual(tested, ["P1", "P2", "P3", "P4"])

    def test_panels(self):
        target = [47, 48, 266]
        p = panels(target, 17)
        self.assertEqual(list(map(len, p.values())), [277, 208, 138, 69])
        for a, b in zip([0, 25, 50], [25, 50, 75]):
            self.assertTrue(set(p[b]) < set(p[a]))
        self.assertFalse(set(target) & set(p[0]))
        np.testing.assert_equal(p[75], panels(target, 17)[75])
        self.assertFalse(np.array_equal(p[75], panels(target, 29)[75]))

    def test_fit_is_training_only(self):
        x = np.random.default_rng(7).normal(size=(10, 4))
        y = x[:, 0].copy()
        train = np.arange(10) < 7
        k = kernel(x, train)
        z = (x - x[train].mean(0)) / x[train].std(0) / 2
        beta = np.linalg.solve(z[train].T @ z[train] + np.eye(4), z[train].T @ y[train])
        expected = z[~train] @ beta
        y[~train] = np.nan
        np.testing.assert_allclose(predict(k, train, y), expected)
        x[-1] *= 1e6
        np.testing.assert_allclose(kernel(x, train)[:-1], k[:-1])

    def test_shuffle_and_ties(self):
        slides = np.repeat(["a", "b", "c"], 10)
        idx = shuffle_within_slides(slides, 17)
        np.testing.assert_equal(slides[idx], slides)
        np.testing.assert_equal(np.sort(idx), np.arange(30))
        self.assertTrue(np.any(idx != np.arange(30)))
        np.testing.assert_equal(ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])

    def test_ambiguous_gene_match(self):
        x = np.array([[1, 2, 2, 0], [2, 3, 3, 1], [3, 2, 2, 0]])
        self.assertEqual(match(x, x, list("ABCD")), ["A", None, None, None])

    def test_bad_padding_or_pseudobulk(self):
        x = np.zeros((200, 280), np.float32)
        xy = np.full((200, 2), -1)
        x[1, 0], xy[1] = 4, (1, 2)

        def batch():
            return pa.record_batch(
                {
                    "mask": [(np.arange(200) == 1).tolist()],
                    "cell_coords": [xy.tolist()],
                    "gexp": [x.tolist()],
                    "spot_gexp": [[[4] + [0] * 279]],
                }
            )

        self.assertEqual(read_niche(batch(), 0)[1].sum(), 4)
        x[0, 1] = 1
        with self.assertRaises(ValueError):
            read_niche(batch(), 0)
        x[0, 1], x[1, 0] = 0, 5
        with self.assertRaises(ValueError):
            read_niche(batch(), 0)


if __name__ == "__main__":
    unittest.main()
