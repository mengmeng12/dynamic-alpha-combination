import unittest

import numpy as np
import pandas as pd

from overlay import cross_blend, PROBS, class_means, map_forecasts, matched


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2000-01-31")
        self.cut = pd.Timestamp("2000-01-01")
        self.labels = pd.DataFrame({"date": pd.Timestamp("1999-10-29"),
                                    "forward_return": np.arange(10) / 100,
                                    "label_available_at": pd.Timestamp("1999-12-01")})

    def test_incomplete_cohort(self):
        late = self.labels.assign(date=pd.Timestamp("1999-11-30"),forward_return=1.)
        late.loc[0, "label_available_at"] = self.cut
        means = class_means(pd.concat([self.labels,late],ignore_index=True),self.cut)
        np.testing.assert_allclose(means, [-.04,-.02,0,.02,.04], atol=1e-14)

    def test_no_indirect_f15(self):
        base = pd.DataFrame(dict(date=self.day,ticker=list("abcde"),ridge=0.,
                                 ridge_no15=np.arange(5)))
        p = pd.DataFrame(np.eye(5), columns=PROBS).assign(
            date=self.day, ticker=base.ticker, model_id="tree",
            include_F15=False,training_cutoff=self.cut, available_at=self.day,horizon="M")
        z = map_forecasts(self.labels,p,base,"tree",False)
        np.testing.assert_allclose(z.blend, np.arange(-2,3)*.51,atol=1e-14)
        with self.assertRaises(ValueError):
            map_forecasts(self.labels,p,base,"tree",True)
        with self.assertRaises(ValueError):
            matched(base,p.iloc[:-1])

    def test_switch_branches_by_key(self):
        a = pd.DataFrame(dict(date=self.day,ticker=list("ab"),direct=[1.,2.],mapped=8.))
        b = pd.DataFrame(dict(date=self.day,ticker=list("ba"),direct=9.,mapped=[4.,3.]))
        np.testing.assert_allclose(cross_blend(a,b).blend,[2.,3.])
        np.testing.assert_allclose(cross_blend(b,a).blend,[8.5,8.5])
