import unittest

import numpy as np
from scipy.stats import spearmanr

from weak_signals import GRID, duplicate, fit_year, ic_filter, panel, path, prepare


class WeakSignalsTests(unittest.TestCase):
    def test_no_unmatured_or_future_labels(self):
        x, y = panel("dense", 0.8)
        for screened in (False, True):
            original, _ = fit_year(x, y, 60, screened)
            changed = y.copy()
            changed[59:] += 1000
            forecast, _ = fit_year(x, changed, 60, screened)
            for model in GRID:
                np.testing.assert_array_equal(original[model], forecast[model])

    def test_future_features_do_not_affect_fit(self):
        x, y = panel("dense", 0.8)
        a, z, _ = prepare(x, y, 60, True)
        x[59:] += 1000
        b, w, _ = prepare(x, y, 60, True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(z, w)
        self.assertEqual(len(w), 59 * 24)
        np.testing.assert_allclose(a.mean(0), 0.0, atol=1e-12)
        np.testing.assert_allclose(a.std(0), 1.0, atol=1e-12)

    def test_duplicate_and_penalty(self):
        x, y = panel("sparse", 0.0)
        a, z, b = prepare(x, y, 60, False)
        def predict(train, test):
            return path("ridge", train, z, test, [0.1])
        reference = predict(a, b)
        corrected = predict(duplicate(a, True), duplicate(b, True))
        naive = predict(duplicate(a, False), duplicate(b, False))
        np.testing.assert_allclose(reference, corrected, atol=1e-10, rtol=0)
        self.assertGreater(np.max(np.abs(naive - reference)), 1e-5)

    def test_ic_screen_against_spearman(self):
        x, y = panel("sparse", 0.0)
        ic = np.array([[spearmanr(m[:, j], r).statistic for j in range(5)]
                       for m, r in zip(x[:10], y[:10])])
        np.testing.assert_array_equal(ic_filter(x[:10, :, :5], y[:10]),
                                      abs(ic.mean(0) / ic.std(0, ddof=1)) >= 0.20)

    def test_empty_screen_predicts_zero(self):
        for model, grid in GRID.items():
            pred = path(model, np.empty((20, 0)), np.ones(20), np.empty((5, 0)), grid)
            np.testing.assert_array_equal(pred, np.zeros((5, 9)))


if __name__ == "__main__":
    unittest.main()
