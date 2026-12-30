# Historical factor combinations · development study

## Protocol · 2026-12-30 · before the first fit

**Primary question.** Does removing F15 from the 45-factor Ridge forecast increase the average monthly squared error? Compare removed minus full MSE over January 2000 through October 2009. Use 10,000 paired moving-block samples of six consecutive months, seed 42, and a percentile 95% interval. A nonpositive lower bound precludes an incremental-value claim. F91, other models, family attribution and trading are descriptive. No promotion to review or trading on this development exercise.

**Inputs.** Verify the P1 development package. Use the 45 original factors without SD21. At each formation close rank available scores cross-sectionally with average ties, center at the midrank, divide by the available count, and assign missing scores zero centered rank. This fixed transformation uses only that day's known scores. Predict simple return from next close to the first close after next month-end minus the observed cohort mean. Missing returns never affect ranks or positions. Report forecast loss across priced names, then average months equally.

**Validation.** Refit each January on expanding windows starting in 1990, including only cohorts fully mature before January 1. Use the preceding two calendar years as separate inner validation windows, restricting validation outcomes to those mature by the outer cutoff. Repeat the historical cutoff, transformations and screening at each inner fit. Equalize total training weight across months, scale features by training RMS, use no intercept and center each forecast cross-section. The zero forecast holds cash. For equal, historical Rank IC and ICIR directions, use nonnegative training least squares to scale the combined score into return units. Also fit OLS, Ridge, Lasso, Elastic Net (50% L1 mix), and Ridge after training-only absolute Rank ICIR ≥ 0.20 screening. An empty screen predicts zero. Compare nine log-spaced penalties per model on monthly validation MSE. Ridge uses 1000 through 0.001, the other penalties 0.1 through 0.000001. Refit and retune Ridge after removing F15 or F91 separately. Hand off the selected Ridge's inner validation RMSE as an aggregate historical error proxy.

**Attribution.** Hold Ridge penalty at 0.1 for a separate cooperative game. Group F01–09 (price), F10–20 (risk and dependence), F21–30 (residuals and beta), F31–40 (peers and paths) and F91–95 (liquidity). Evaluate all 32 coalitions on identical rows. Value equals zero-forecast MSE minus coalition MSE. Compare exact Shapley allocations with dropping a family from the full fixed model. Duplicate the standardized F15 column at the full model's selected penalty. After dividing both copies by √2, stop attribution if the maximum prediction difference exceeds 1e-10.

**Portfolios.** Use common dollar-neutral exposure limits of one per leg, not volatility targeting. Equal weights in top and bottom fifths using average ranks, k = floor(N/5), long rank > N − k and short rank ≤ k. An explicitly flat forecast holds cash. An empty nonconstant leg is unpriced. Charge 0, 5, 10 and 20 bp per dollar of absolute change from drifted signed weights, including entry and liquidation. A missing held return invalidates that spread and the following turnover. Match priced months for cost comparisons. These are indicative spreads per unit long, before borrow, financing, impact or capacity constraints.

## Development results

**F15 did not clear the primary test.** Removing F15 raised loss in 56 of 118 months. The mean removal effect was −0.6562 in millionths of squared decimal return, with a 95% block interval [−1.6328, +0.5306]. Removing F91 raised loss in 77 months, averaging +16.0515 [6.7763, 28.9165] in the same units. F91 is exploratory. Its liquidity exposure may prove costly or redundant against traded value. Neither contrast establishes implementable alpha.

We verified 238 development formations in the selected FRE 7241 panel. The ten annual fits generated 77,037 evaluation predictions per model. Eight missing returns left 77,029 observations for forecast scoring. Every model used the same evaluation rows for MSE. Relative MSE divides mean monthly MSE by the zero forecast's 0.0156694805. Rank IC averages months with nonconstant predictions. Lasso and Elastic Net had 96 such months. Other active directions had 118. The ICIR screen kept two to five predictors. The median cosine similarity of successive annual Ridge coefficient vectors on the centered rank scale was 0.8961.

Portfolio columns use 107 jointly priced months including the first and last. Each monthly return is in bp per unit of long notional, after the stated one-way charge. Traded is absolute dollars changed per unit long. SD is the sample monthly standard deviation at 10 bp. Cash months are included. Differences in realized risk are large despite common exposure limits.

| Model | Relative MSE | Rank IC | Priced | Traded | 0 bp | 5 bp | 10 bp | 20 bp | SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero | 1 | — | 118 | 0 | 0 | 0 | 0 | 0 | 0 |
| Equal, calibrated | 1 | — | 118 | 0 | 0 | 0 | 0 | 0 | 0 |
| IC | 1.001699 | .00335 | 115 | 1.918 | 61.64 | 52.05 | 42.46 | 23.27 | 656.8 |
| ICIR | 1.001748 | .00604 | 115 | 2.499 | 59.55 | 47.05 | 34.56 | 9.57 | 572.9 |
| OLS | .999033 | .01492 | 112 | 1.893 | 157.85 | 148.39 | 138.92 | 119.99 | 771.8 |
| Ridge | .997461 | .01756 | 114 | 1.717 | 183.96 | 175.37 | 166.79 | 149.62 | 871.7 |
| Ridge without F15 | .997419 | .01826 | 116 | 1.735 | 182.34 | 173.67 | 165.00 | 147.65 | 853.7 |
| Ridge without F91 | .998486 | .01162 | 113 | 1.756 | 159.37 | 150.60 | 141.82 | 124.26 | 860.5 |
| Screened Ridge | 1.000051 | .01067 | 110 | 3.109 | 44.16 | 28.62 | 13.07 | −18.02 | 465.9 |
| Lasso | .998073 | .02191 | 116 | 1.519 | 121.33 | 113.74 | 106.14 | 90.95 | 669.2 |
| Elastic Net | .997374 | .02231 | 116 | 1.459 | 120.68 | 113.38 | 106.09 | 91.50 | 659.6 |

The equal-weight direction received zero from its nonnegative calibration in every fit. As an added diagnostic, directly averaging unscaled centered ranks gave Rank IC .00164 and 114 priced months. On the 107 common months its traded amount was 1.314 and spreads were −96.23, −102.80, −109.37 and −122.50 bp respectively. No return-unit MSE is assigned to raw ranks. Ridge selected its strongest penalty for 2008 and 2009. Quintile trading can still take full exposure when forecasts are very close to zero.

## Family game

At fixed Ridge penalty 0.1, the full model improved MSE by 27.7056 millionths versus zero. Shapley values sum to that gain. Deletion measures the increase in MSE after removing the named family. A family can contribute in small coalitions yet be replaceable in the full model. This explains the different signs for the risk family without establishing an individual F15 effect. This separate portfolio comparison uses the intersection of the six fixed models' priced dates, also 107 months.

| Removed family | Shapley | Deletion | Rank IC | Traded | 0 bp | 5 bp | 10 bp | 20 bp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | — | — | .01586 | 1.911 | 161.39 | 151.84 | 142.28 | 123.16 |
| Price | −7.2366 | −9.0943 | .01885 | 1.869 | 176.21 | 166.86 | 157.52 | 138.83 |
| Risk | 5.1899 | −1.7527 | .01848 | 1.968 | 163.87 | 154.04 | 144.20 | 124.52 |
| Residuals | −.2600 | −4.9846 | .01404 | 1.899 | 154.52 | 145.02 | 135.52 | 116.53 |
| Peers | 5.9275 | −.6226 | .01655 | 1.851 | 154.47 | 145.21 | 135.96 | 117.45 |
| Liquidity | 24.0847 | 16.6979 | .00800 | 1.881 | 109.85 | 100.45 | 91.04 | 72.24 |

Duplicating standardized F15 changed predictions by up to .00057674 in decimal units because two copies can split the coefficient and halve its squared penalty. Correcting their scale reduced the maximum difference to 4.34 × 10⁻¹⁷. This checks the penalty implementation only.

## Audit, handoff and limits

The initial training IC calculation ranked the target before matching each factor's observations. Recomputing both ranks on paired observations changed IC and ICIR baseline predictions only. Initial relative MSEs were 1.001736 and 1.001786 with net 10 bp spreads of 42.59 and 32.04 bp. All remaining predictions matched exactly. The screen and primary result were unchanged.

The private monthly handoff contains keys, the full and reduced forecasts, availability, exclusive annual cutoff, entry, exit, label maturity, units, model version and aggregate inner validation RMSE for full Ridge. This selected-model proxy can be optimistic. It is neither security-specific uncertainty nor an expected log return. No daily horizon can be inferred.

Historical membership, adjustments, delistings and execution quality remain unverified. Missing held prices and unknown drift restrict the trading sample. The panels share nominal limits, with no volatility or turnover matching. The block intervals describe a single development history. No multiplicity adjustment was applied to secondary diagnostics. Keep the review period closed.

## Reproduction

Use the authorized local development package, NumPy, pandas, PyArrow, scikit-learn and threadpoolctl. Choose a fresh private output directory for every fit. The tests need no historical panel. Seven synthetic checks passed, including missing prices, boundary costs, maturity, paired ranks, future-label perturbation and Shapley efficiency.

```sh
python -B -m unittest -v test_history
python -B history.py --out runs/history_replication
```
