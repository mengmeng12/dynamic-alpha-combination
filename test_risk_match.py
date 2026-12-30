import unittest
import numpy as np
import pandas as pd
from risk_match import budgets, trades


class TestScaling(unittest.TestCase):
    def test_clock(self):
        dates = pd.date_range("2001-01-01",periods=14)
        gross = pd.DataFrame(dict(a=np.arange(14.), b=2*np.arange(14.)),index=dates)
        gross.iloc[-2, 0] = 1e6
        scale = budgets(gross, pd.Series(dates+pd.Timedelta(days=1),index=dates))
        np.testing.assert_allclose(scale.iloc[-1],[1., .5])
        self.assertFalse(scale.iloc[:-1].any().any())

    def test_drift(self):
        panel = pd.DataFrame(dict(date=np.repeat([1,2,3],5), ticker=list("ABCDE")*3,
                                  score=list(range(5))*3, forward_return=0.))
        scale = pd.Series([0.,.4,1.],index=[1,2,3])
        np.testing.assert_allclose(trades(panel,"score",scale).traded,[0,.8,3.2])
        panel.loc[5,"forward_return"] = np.nan
        tab = trades(panel,"score",scale)
        self.assertTrue(np.isnan(tab.gross[2]) and np.isnan(tab.traded[3]))

    def test_fixed_notional(self):
        panel = pd.DataFrame(dict(date=np.repeat([1,2],5), ticker=list("ABCDE")*2,
                                  score=list(range(5))*2, forward_return=0.))
        panel.loc[4,"forward_return"] = .1
        scale = pd.Series([1.,1.],index=[1,2])
        np.testing.assert_allclose(trades(panel,"score",scale).traded,[2,2.1])
