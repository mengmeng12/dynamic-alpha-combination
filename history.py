"""P4 monthly forecasts. Private input and output are development only."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
KEY = ["date", "ticker"]
FACTORS = [f"F{i:02}" for i in (*range(1, 41), *range(91, 96))]
FAMILIES = ["price", "risk", "residual", "peer", "liquidity"]
GROUP = np.repeat(np.arange(5), [9, 11, 10, 10, 5])
RIDGE = np.logspace(3, -3, 9)
L1 = np.logspace(-1, -6, 9)
TUNED = ["ridge", "ridge_no15", "ridge_no91", "screened", "lasso", "elastic"]
BASE = ["zero", "ew", "ic", "icir", "ols"]
RATES = (0, 5, 10, 20)


def read_panel():
    source = ROOT.parent / "alpha-research-inputs"
    sys.path.insert(0, str(source))
    import inputs
    if Path(inputs.__file__).resolve() != (source / "inputs.py").resolve():
        raise ImportError("Wrong P1 verifier")
    folder = source / "runs" / "dev_v1"
    inputs.verify(folder)
    x = pd.read_parquet(folder / "features.parquet")
    y = pd.read_parquet(folder / "labels.parquet", filters=[("horizon", "=", "M")])
    frame = x.merge(y, on=KEY, validate="1:1")
    if len(frame) != len(x) or frame.date.nunique() != 238 or frame.exit.isna().any():
        raise ValueError("Wrong development universe")
    frame["target"] = frame.forward_return - frame.groupby("date").forward_return.transform("mean")
    return frame


def rank_scores(frame):
    group = frame.groupby("date")[FACTORS]
    n = group.transform("count")
    return ((group.rank() - (n + 1) / 2) / n).fillna(0)


def mature(frame, cutoff):
    g = frame.groupby("date").label_available_at
    return ((g.transform("count") == g.transform("size")) &
            (g.transform("max") < cutoff) & frame.target.notna())


def historical_ic(frame):
    observed = frame.loc[frame.target.notna()]
    records = {}
    for date, block in observed.groupby("date"):
        x = block[FACTORS]
        y = pd.DataFrame(np.broadcast_to(block.target.to_numpy()[:, None], x.shape),
                         columns=x.columns, index=x.index).where(x.notna())
        records[date] = x.rank().corrwith(y.rank(), axis=0)
    return pd.DataFrame.from_dict(records, orient="index")


def fit_inputs(frame, scores, correlations, year):
    use = mature(frame, pd.Timestamp(year, 1, 1))
    dates = frame.loc[use, "date"]
    freq = dates.groupby(dates).transform("size").to_numpy()
    # X'X and X'y divided by row count give month-balanced moments.
    weight = np.sqrt(len(freq) / (dates.nunique() * freq))
    x = scores.loc[use].to_numpy() * weight[:, None]
    sd = np.sqrt(np.mean(x*x, axis=0))
    sd[sd == 0] = 1
    a = x / sd
    y = frame.loc[use, "target"].to_numpy() * weight
    ic = correlations.loc[dates.unique()]
    avg = ic.mean().fillna(0).to_numpy()
    ir = (ic.mean() / ic.std().replace(0, np.nan)).fillna(0).to_numpy()
    return a, y, sd, avg, ir


def ridge_path(gram, rhs, keep, penalties):
    out = np.zeros((len(rhs), len(penalties)))
    if keep.any():
        cov = gram[np.ix_(keep, keep)]
        eye = np.eye(len(cov))
        out[keep] = np.column_stack([np.linalg.solve(cov + p * eye, rhs[keep])
                                    for p in penalties])
    return out


def paths(fit):
    a, y, sd, ic, ir = fit
    gram, rhs = a.T @ a / len(y), a.T @ y / len(y)
    all_in = np.ones(len(FACTORS), dtype=bool)
    result = {}
    for key, keep in [("ridge", all_in), ("ridge_no15", np.array(FACTORS) != "F15"),
                      ("ridge_no91", np.array(FACTORS) != "F91"), ("screened", abs(ir) >= .20)]:
        result[key] = ridge_path(gram, rhs, keep, RIDGE)
    for key, mix in (("lasso", 1.0), ("elastic", .5)):
        _, result[key], _ = enet_path(a, y, alphas=L1, l1_ratio=mix, max_iter=30000,
                                     precompute=True, tol=1e-7)
    return result


def baseline(fit):
    a, y, sd, ic, ir = fit
    result = {"zero": np.zeros(a.shape[1]), "ols": np.linalg.lstsq(a, y, rcond=None)[0]}
    for key, coef in [("ew", np.ones(len(ic))), ("ic", ic), ("icir", ir)]:
        score = a @ coef
        denom = score @ score
        result[key] = coef * max(0, (score @ y) / denom) if denom > 0 else coef * 0
    return result


def center(values, dates):
    df = pd.DataFrame(values)
    return (df - df.groupby(np.asarray(dates)).transform("mean")).to_numpy()


def tune(frame, scores, ic, year, cache):
    losses = {name: [] for name in TUNED}
    for v in [year - 2, year - 1]:
        if v not in cache:
            fit = fit_inputs(frame, scores, ic, v)
            cache[v] = (fit[2], paths(fit))
        sd, models = cache[v]
        ix = frame.date.dt.year == v
        block = frame.loc[ix]
        valid = mature(block, pd.Timestamp(year, 1, 1)).to_numpy()
        b = scores.loc[ix].to_numpy() / sd
        for name, coefs in models.items():
            pred = center(b @ coefs, block.date)
            err = (pred - block.target.to_numpy()[:, None])**2
            losses[name].append(pd.DataFrame(err[valid]).groupby(block.date.to_numpy()[valid]).mean())
    risk = {name: pd.concat(parts).mean().to_numpy() for name, parts in losses.items()}
    return {name: int(vec.argmin()) for name, vec in risk.items()}, np.sqrt(min(risk["ridge"]))


def duplicate_check(a, y, b, penalty, reference):
    # Standardize first. Rescaling before standardization would be undone.
    j = FACTORS.index("F15")
    errors = []
    for scale in (1, np.sqrt(2)):
        def copy(x):
            return np.column_stack((np.delete(x, j, axis=1), x[:, j] / scale, x[:, j] / scale))
        d = copy(a)
        coef = np.linalg.solve(d.T @ d / len(y) + penalty * np.eye(d.shape[1]), d.T @ y / len(y))
        errors.append(np.max(abs(copy(b) @ coef - reference)))
    if not errors[1] <= 1e-10:
        raise ValueError("Duplicate control failed")
    return errors


def generate(frame):
    scores = rank_scores(frame)
    ic = historical_ic(frame)
    pieces, errors, cache, weights = [], [], {}, []
    for year in range(2000, 2010):
        best, rmse = tune(frame, scores, ic, year, cache)
        fit = fit_inputs(frame, scores, ic, year)
        a, y, sd, _, ir = fit
        models = paths(fit)
        cache[year] = sd, models
        coef = baseline(fit)
        coef.update({name: models[name][:, j] for name, j in best.items()})
        weights.append(coef["ridge"] / sd)
        gram, rhs = a.T @ a / len(y), a.T @ y / len(y)
        for s in range(32):
            keep = (s & (1 << GROUP)) > 0
            coef[f"game{s}"] = ridge_path(gram, rhs, keep, [.1])[:, 0]
        ix = frame.date.dt.year == year
        b = scores.loc[ix].to_numpy() / sd
        errors.append(duplicate_check(a, y, b, RIDGE[best["ridge"]], b @ coef["ridge"]))
        block = frame.loc[ix, KEY + ["entry", "exit", "label_available_at",
                                     "available_at", "horizon"]].copy()
        block["cutoff_exclusive"] = pd.Timestamp(year, 1, 1)
        block["error_rmse"] = rmse
        block["model_version"] = "p4_ridge_dev_v1"
        block["units"] = "decimal_demeaned_simple"
        pred = center(b @ np.column_stack(list(coef.values())), block.date)
        block[list(coef)] = pred
        pieces.append(block)
        print(year, "penalty positions", list(best.values()), "screen count", sum(abs(ir) >= .20))
    print("max duplicate errors", np.max(errors, axis=0))
    print("median successive Ridge coefficient cosine",
          np.median([a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
                     for a, b in zip(weights[:-1], weights[1:])]))
    return pd.concat(pieces, ignore_index=True)


def positions(score):
    if score.nunique() == 1:
        return pd.Series(0., index=score.index)
    ranks, k = score.rank(), len(score) // 5
    long, short = ranks > len(score) - k, ranks <= k
    if not (long.any() and short.any()):
        return pd.Series(np.nan, index=score.index)
    return long / long.sum() - short / short.sum()


def evaluate(frame, col):
    if not np.isfinite(frame[col]).all() or frame.duplicated(KEY).any():
        raise ValueError("Incomplete forecasts or duplicate keys")
    rows = []
    prev = pd.Series(dtype=float)
    for date, grp in frame.groupby("date", sort=True):
        g = grp.set_index("ticker")
        score, ret = g[col], g.forward_return
        w = positions(score)
        obs = g.target.notna()
        mse = ((score[obs] - g.target[obs])**2).mean()
        ic = score[obs].rank().corr(g.target[obs].rank()) if score[obs].nunique() > 1 else np.nan
        valid = w.notna().all() and ret[w != 0].notna().all()
        traded = gross = np.nan
        if valid:
            gross = float(w[w != 0] @ ret[w != 0])
            if prev is not None:
                traded = w.sub(prev, fill_value=0).abs().sum()
            prev = w[w != 0] * (1 + ret[w != 0])
        else:
            prev = None
        rows.append(dict(date=date, mse=mse, ic=ic, gross=gross, traded=traded))
    if prev is not None:
        rows[-1]["traded"] += prev.abs().sum()
    out = pd.DataFrame(rows).set_index("date")
    for rate in RATES:
        out[f"net{rate}"] = out.gross - rate * .0001 * out.traded
    return out


def deliver(frame, out):
    if out.exists():
        raise FileExistsError("Choose a fresh private output folder")
    pred = generate(frame)
    check = frame.loc[frame.date.dt.year >= 2000, KEY].reset_index(drop=True)
    if not pred[KEY].equals(check) or not np.isfinite(pred[BASE + TUNED]).all().all():
        raise ValueError("Invalid deployment keys or values")
    out.mkdir(parents=True)
    pred.to_parquet(out / "predictions.parquet", index=False)
    return pred


RUN = ROOT / "runs" / "history_v1"


def interval(diff):
    rng = np.random.default_rng(42)
    n = len(diff)
    start = rng.integers(n - 5, size=(10000, (n + 5)//6))
    idx = (start[:, :, None] + np.arange(6)).reshape(10000, -1)[:, :n]
    return np.quantile(np.asarray(diff)[idx].mean(axis=1), [.025, .975])


def shapley(values):
    size = len(FAMILIES)
    alloc = {}
    for j, name in enumerate(FAMILIES):
        bit = 1 << j
        alloc[name] = sum((values[s | bit] - values[s]) /
                          (size * math.comb(size - 1, s.bit_count()))
                          for s in range(1 << size) if not s & bit)
    np.testing.assert_allclose(sum(alloc.values()), values[31] - values[0], atol=1e-14)
    return alloc


def report(frame, pred):
    sample = frame.merge(pred[KEY + BASE + TUNED + [f"game{s}" for s in range(32)]],
                         on=KEY, validate="1:1")
    if len(sample) != len(pred) or sample.date.nunique() != 118:
        raise ValueError("Wrong evaluation cohort")
    print("Rows and missing", len(sample), sample.target.isna().sum())
    stats = {name: evaluate(sample, name) for name in BASE + TUNED}
    common = pd.concat([t.net10 for t in stats.values()], axis=1).notna().all(axis=1)
    print("Common months", sum(common))
    for name, t in stats.items():
        print(name, "MSE", round(t.mse.mean(), 10), "relative", round(t.mse.mean() /
              stats["zero"].mse.mean(), 7), "IC", t.ic.count(), round(t.ic.mean(), 6),
              "priced", t.net10.count(), "traded", round(t.traded[common].mean(), 4),
              "cost bp", np.round(t.loc[common, [f"net{c}" for c in RATES]].mean().values * 1e4, 3))
    for name in ["ridge_no15", "ridge_no91"]:
        diff = stats[name].mse - stats["ridge"].mse
        print(name, "difference", diff.mean(), "interval", interval(diff),
              "positive", sum(diff > 0))
    # Secondary diagnostic. Score ranks directly when NNLS maps EW to cash.
    sample["raw_ew"] = rank_scores(sample).mean(axis=1)
    ew = evaluate(sample, "raw_ew")
    print("uncalibrated EW IC, priced, paired count, traded, net bp",
          ew.ic.mean(), ew.net10.count(), (common & ew.net10.notna()).sum(),
          ew.traded[common].mean(), ew.loc[common, [f"net{c}" for c in RATES]].mean().values * 1e4)
    print("Ridge vs raw EW matched net10 bp",
          stats["ridge"].net10[common & ew.net10.notna()].mean() * 1e4)
    print("monthly net10 SD (bp)", {k:round(v.net10[common].std()*1e4,1)
                                     for k,v in stats.items()})
    print("first and last common", common.iloc[0], common.iloc[-1])
    errors = {s: ((sample[f"game{s}"] - sample.target)**2).groupby(sample.date).mean()
              for s in range(32)}
    allocations = shapley({s: errors[0] - error for s, error in errors.items()})
    print("fixed ridge MSE", errors[31].mean(), "gain", (errors[0] - errors[31]).mean())
    for j, family in enumerate(FAMILIES):
        print(family, "Shapley", allocations[family].mean(), "deletion",
              (errors[31 ^ (1 << j)] - errors[31]).mean())


    # The family game deliberately uses a distinct fixed-penalty benchmark.
    family_stats = {"full": evaluate(sample, "game31")}
    for j, name in enumerate(FAMILIES):
        family_stats[name] = evaluate(sample, f"game{31 ^ (1 << j)}")
    matched = pd.concat([v.net10 for v in family_stats.values()], axis=1).notna().all(axis=1)
    print("Fixed family game matched months", matched.sum(), matched.iloc[0], matched.iloc[-1])
    for name, v in family_stats.items():
        print(name, "IC", round(v.ic.mean(), 6), "traded", round(v.traded[matched].mean(), 4),
              "net bp", np.round(v.loc[matched, [f"net{c}" for c in RATES]].mean().values * 1e4, 3))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RUN)
    opt = parser.parse_args()
    with threadpool_limits(limits=1):
        panel = read_panel()
        report(panel, deliver(panel, opt.out))
