"""Synthetic tests of the monthly history workflow."""
import unittest

import numpy as np
import pandas as pd

import history as h


def tiny():
    dates = pd.to_datetime(["2000-01-31", "2000-02-29"])
    return pd.DataFrame(dict(date=dates.repeat(5), ticker=list("ABCDE") * 2,
                             score=[1, 2, 3, 4, 5] * 2,
                             target=[-.1, 0, 0, 0, .1] * 2,
                             forward_return=[-.1, 0, 0, 0, .1] * 2))


class HistoryTests(unittest.TestCase):
    def test_maturity(self):
        f = tiny()
        cutoff = pd.Timestamp("2000-04-01")
        f["label_available_at"] = cutoff - pd.Timedelta(days=1)
        f.loc[5, "label_available_at"] = cutoff
        self.assertEqual(h.mature(f, cutoff).sum(), 5)
        f.loc[0, "label_available_at"] = pd.NaT
        self.assertFalse(h.mature(f, cutoff).any())

    def test_monthly_ranks(self):
        f = tiny()
        f[h.FACTORS] = np.tile(f.score.to_numpy()[:, None], (1, 45))
        f.loc[4, "F15"] = np.nan
        f.loc[5:, "F15"] = 22
        scores = h.rank_scores(f)
        np.testing.assert_allclose(scores.F15[:5], [-.375, -.125, .125, .375, 0])
        np.testing.assert_allclose(scores.F15[5:], 0)
        f["target"] = [1., 3., 4., 5., 2.] * 2
        ic = h.historical_ic(f)
        self.assertAlmostEqual(ic.F15.iloc[0], 1)
        self.assertTrue(np.isnan(ic.F15.iloc[1]))

    def test_round_trip_and_drift(self):
        t = h.evaluate(tiny(), "score")
        np.testing.assert_allclose(t.gross, [.2, .2])
        np.testing.assert_allclose(t.traded, [2., .2 + 2.])
        np.testing.assert_allclose(t.net10, [.198, .1978])

    def test_held_vs_unheld_missing(self):
        f = tiny()
        f.loc[2, ["forward_return", "target"]] = np.nan
        self.assertTrue(h.evaluate(f, "score").net10.notna().all())
        f.loc[4, ["forward_return", "target"]] = np.nan
        t = h.evaluate(f, "score")
        self.assertTrue(t.net10.isna().all())
        self.assertTrue(np.isnan(t.gross.iloc[0]))
        self.assertAlmostEqual(t.gross.iloc[1], .2)

    def test_cash_and_empty_leg(self):
        f = tiny()
        f["score"] = 0
        np.testing.assert_allclose(h.evaluate(f, "score").net10, 0.)
        f.loc[4, "score"] = 1
        self.assertTrue(np.isnan(h.evaluate(f, "score").gross.iloc[0]))

    def test_duplicate_and_shapley(self):
        rng = np.random.default_rng(42)
        a, y, b = rng.normal(size=(200, 45)), rng.normal(size=200), rng.normal(size=(20, 45))
        ref = b @ np.linalg.solve(a.T @ a / 200 + .1 * np.eye(45), a.T @ y / 200)
        raw, corrected = h.duplicate_check(a, y, b, .1, ref)
        self.assertLess(corrected, 1e-10)
        self.assertGreater(raw, 1e-7)
        values = {s: float(s & 3 == 3) for s in range(32)}
        np.testing.assert_allclose(list(h.shapley(values).values()), [.5, .5, 0, 0, 0])

    def test_tuning_future_labels(self):
        rng = np.random.default_rng(45)
        date = pd.date_range("1996-01-31", periods=60, freq="ME").repeat(10)
        f = pd.DataFrame(rng.normal(size=(len(date), 45)), columns=h.FACTORS)
        f["date"], f["target"] = date, rng.normal(0, .04, len(date))
        f["label_available_at"] = date + pd.Timedelta(days=35)
        def tune():
            return h.tune(f, h.rank_scores(f), h.historical_ic(f), 2000, {})
        first = tune()
        f.loc[f.label_available_at >= "2000-01-01", "target"] *= -500
        self.assertEqual(tune(), first)


if __name__ == "__main__":
    unittest.main()
