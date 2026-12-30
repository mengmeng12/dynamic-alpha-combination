"""Matched ex-ante volatility diagnostic for the three historical Ridge arms."""
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("ridge", "ridge_no15", "ridge_no91")


def budgets(gross, exits):
    if not exits.index.equals(gross.index) or not (exits.index < exits).all():
        raise ValueError("Invalid maturity")
    scales = pd.DataFrame(0., index=gross.index, columns=gross.columns)
    for date in gross.index:
        window = gross.loc[exits < date].tail(24).dropna()
        if len(window) >= 12:
            vol = window.std()
            if vol.gt(0).all():
                scales.loc[date] = vol.min()/vol
    return scales


def trades(panel, col, scale):
    """Equal quintiles, then scale both legs before charging for changes."""
    x = panel.pivot(index="date", columns="ticker", values=col)
    y = panel.pivot(index="date", columns="ticker", values="forward_return")
    if not x.index.equals(scale.index) or not scale.between(0,1).all():
        raise ValueError("Invalid scale")
    ranks = x.rank(axis=1)
    n = x.count(axis=1)
    k = n // 5
    legs = [ranks.gt(n-k, axis=0), ranks.le(k, axis=0)]
    targets, drift, returns = [], [], []
    for members in legs:
        count = members.sum(1)
        if ((scale > 0) & count.eq(0)).any():
            raise ValueError("Empty active leg")
        unit = members.div(count.clip(lower=1), axis=0)
        targets.append(unit.mul(scale, axis=0))
        after = unit * (1 + y.where(members, 0))
        total = after.sum(1, skipna=False)
        returns.append(((total-1)*scale).where(scale > 0, 0.))
        drift.append(after.mul(scale, axis=0)
                     .where(scale > 0, 0., axis=0))
    prior = (drift[0]-drift[1]).shift(1, fill_value=0.)
    traded = (targets[0]-targets[1]-prior).abs().sum(1, skipna=False)
    traded.iloc[-1] += (drift[0]-drift[1]).iloc[-1].abs().sum(skipna=False)
    gross = returns[0]-returns[1]
    return pd.DataFrame({"gross": gross, "traded": traded.where(gross.notna())})


def main():
    from history import read_panel, evaluate
    pred = pd.read_parquet(Path(__file__).parent/"runs/history_v1/predictions.parquet")
    panel = read_panel().merge(pred[["date","ticker",*ARMS]],on=["date","ticker"],
                               validate="1:1")
    exits = panel.groupby("date").exit.max()
    gross = {}
    for col in ARMS:
        tab = trades(panel, col, pd.Series(1., index=exits.index))
        check = evaluate(panel, col)
        np.testing.assert_allclose(tab.gross, check.gross, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(tab.traded, check.traded, atol=1e-12, equal_nan=True)
        gross[col] = tab.gross
    scale = budgets(pd.DataFrame(gross), exits)
    tables = {c:trades(panel, c, scale[c]) for c in ARMS}
    mask = scale.gt(0).all(1) & pd.concat(tables,axis=1).notna().all(1)
    print("active and jointly priced", mask.sum(), "of",len(mask))
    same = pd.DataFrame(gross).loc[mask]
    for col, tab in tables.items():
        raw = evaluate(panel,col).loc[mask]
        print(col, "same dates, unscaled net10 bp", raw.net10.mean()*1e4)
        np.testing.assert_allclose(raw.gross,same[col])
        sample = tab.loc[mask]
        print(col, "leg size",scale.loc[mask,col].mean(),"turnover",sample.traded.mean(),
              "gross vol",sample.gross.std(),"net bp",
              [round((sample.gross*1e4 - fee*sample.traded).mean(),3)
               for fee in (0,5,10,20)])


if __name__ == "__main__":
    main()
