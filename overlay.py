"""Frozen P3 probability mapping and P4 ablation, with matched annual cutoffs."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["date", "ticker"]
PROBS = [f"p{j}" for j in range(1, 6)]


def class_means(labels, cutoff):
    """Estimate each class payoff from full cohorts observable by cutoff."""
    clock = labels.groupby("date").label_available_at
    mature = (clock.transform("max") < cutoff) & (clock.transform("size") == clock.transform("count"))
    observed = labels.loc[mature & labels.forward_return.notna()].copy()
    if observed.empty or (observed.date >= cutoff).any():
        raise ValueError("No valid calibration window")
    by_date = observed.groupby("date").forward_return
    group = np.ceil(5 * by_date.rank(method="average", pct=True)).astype(int)
    centered = observed.forward_return - by_date.transform("mean")
    per_month = centered.groupby([observed.date, group]).mean().unstack()
    if list(per_month) != [1, 2, 3, 4, 5] or per_month.isna().any().any():
        raise ValueError("Incomplete classes")
    return per_month.mean(0).to_numpy()


def matched(base, forecast):
    m = base.merge(forecast, how="outer", on=KEY, validate="one_to_one", indicator=True)
    if not m._merge.eq("both").all():
        raise ValueError("Mismatched prediction keys")
    return m.drop(columns="_merge")


def map_forecasts(labels, probabilities, base, model, include):
    p = probabilities.loc[(probabilities.model_id == model) &
                          (probabilities.include_F15 == include)].copy()
    if (p.empty or p.duplicated(KEY).any() or not p.horizon.eq("M").all()
            or not p.available_at.eq(p.date).all()
            or not p.training_cutoff.eq(pd.to_datetime(p.date.dt.year.astype(str)+"-01-01")).all()
            or not np.allclose(p[PROBS].sum(1), 1) or not np.isfinite(p[PROBS]).all().all()
            or not ((p[PROBS] >= 0) & (p[PROBS] <= 1)).all().all()):
        raise ValueError("Invalid forecast")
    for cutoff, batch in p.groupby("training_cutoff"):
        p.loc[batch.index, "mapped"] = batch[PROBS].to_numpy() @ class_means(labels, cutoff)
    # Delete F15 in both upstream and downstream predictions.
    feature = "ridge" if include else "ridge_no15"
    z = matched(base[KEY+[feature]].rename(columns={feature:"direct"}), p[KEY+["mapped"]])
    if not np.isfinite(z[["direct","mapped"]]).all().all():
        raise ValueError("Incomplete forecast")
    for name in ("direct", "mapped"):
        z[name] -= z.groupby("date")[name].transform("mean")
    z["blend"] = (z.direct + z.mapped) / 2
    return z


def cross_blend(direct, mapped):
    z = matched(direct[KEY+["direct"]], mapped[KEY+["mapped"]])
    z["blend"] = (z.direct + z.mapped)/2
    return z


def score(z, labels):
    evaluation = labels.loc[labels.date.dt.year >= 2000, KEY+["forward_return"]]
    w = matched(z, evaluation).dropna(subset=["forward_return"])
    y = w.forward_return - w.groupby("date").forward_return.transform("mean")
    mse = w[["direct","mapped","blend"]].sub(y, axis=0).pow(2).groupby(w.date).mean()
    monthly_ic = {}
    for name in mse.columns:
        monthly_ic[name] = w.groupby("date")[name].rank().groupby(w.date).corr(
            y.groupby(w.date).rank()).mean()
    if not mse.index.to_period("M").equals(pd.period_range("2000-01","2009-10",freq="M")):
        raise ValueError("Unexpected calendar")
    return mse, monthly_ic, len(w)


def interval(diff):
    rng = np.random.default_rng(42)
    start = rng.integers(len(diff)-5, size=(10000,(len(diff)+5)//6))
    ix = (start[:,:,None]+np.arange(6)).reshape(10000,-1)[:,:len(diff)]
    return np.r_[diff.mean(), np.quantile(np.asarray(diff)[ix].mean(1), [.025,.975])]


def main():
    sys.path[:0] = [str(HERE.parent / d) for d in ("alpha-research-inputs", "information-theoretic-alpha")]
    import inputs
    import p3_delivery
    root = HERE.parent / "alpha-research-inputs" / "runs" / "dev_v1"
    inputs.verify(root)
    y = pd.read_parquet(root/"labels.parquet", filters=[("horizon","=","M")])
    probs = p3_delivery.load_predictions()
    import history
    common = history.read_panel()
    hist = pd.read_parquet(HERE/"runs/history_v1/predictions.parquet")
    if not hist.available_at.eq(hist.date).all() or not hist.cutoff_exclusive.eq(
            pd.to_datetime(hist.date.dt.year.astype(str)+"-01-01")).all():
        raise ValueError("P4 cutoff")
    for model in ("tree","logit"):
        losses, net, arms = {}, {}, {}
        for flag in (True, False):
            preds = map_forecasts(y, probs, hist, model, flag)
            arms[flag] = preds
            mse, ic, n = score(preds, y)
            panel = matched(common.loc[common.date.dt.year >= 2000], preds)
            for col in ("direct","mapped","blend"):
                metrics = history.evaluate(panel, col)
                np.testing.assert_allclose(metrics.mse, mse[col], atol=1e-12, rtol=0)
                net[f"{col}_{flag}"] = metrics.net10*1e4
            losses[flag] = mse
            print(model, flag, n, "MSE", mse.mean().to_dict(), "rank IC", ic)
            print("direct minus blend", interval(mse.direct-mse.blend))
        if model == "tree":
            for flag in (True, False):
                for label, pair in (("P3 removed", (True, False)), ("Ridge removed", (False, True))):
                    if not flag:
                        label, pair = label.replace("removed", "added"), pair[::-1]
                    mix = cross_blend(arms[pair[0]], arms[pair[1]])
                    loss = score(mix, y)[0].blend
                    print(label, "MSE change", interval(loss-losses[flag].blend))
        priced = pd.DataFrame(net).dropna()
        print(model, "matched net bp", len(priced), priced.mean().round(3).to_dict())
        print("blend without minus with F15", interval(losses[False].blend-losses[True].blend))


if __name__ == "__main__":
    main()
