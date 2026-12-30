import unittest

import numpy as np
from controlled import ACTIVE, CORR, draw, fold, population_variance, trial


class ControlledTest(unittest.TestCase):
    def test_variance(self):
        for k in ACTIVE:
            for rho in CORR:
                _, _, b = draw(42, rho, k)
                self.assertEqual(np.count_nonzero(b), k)
                self.assertAlmostEqual(population_variance(b, rho), .05)

    def test_purge_and_training(self):
        x, y, _ = draw(3, .4, 8)
        part = fold(x, y, 59, 60, 83)
        y[59:] += 10
        x[59:] *= 2
        other = fold(x, y, 59, 60, 83)
        for a, b in zip([*part[:2], *part[-1]], [*other[:2], *other[-1]]):
            np.testing.assert_array_equal(a, b)

    def test_fit(self):
        mse = trial(4, .95, 2)
        self.assertEqual(mse.shape, (4, 3))
        self.assertTrue(np.isfinite(mse).all())
