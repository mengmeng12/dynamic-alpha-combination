# Two extensions to the historical study

## Protocol · 2026-12-30

**Probability overlay.** Compare the direct P4 Ridge forecast, the P3 probability forecast and their fixed equal blend. Repeat after removing F15 throughout. Use the shallow trees as the primary overlay and logistic regression for sensitivity. Estimate class means of cross-sectionally demeaned simple returns on the P1 development panel using only whole monthly cohorts that have matured before each January refit. Map five probabilities to a return forecast by taking their dot product with these five means. Center forecasts by formation date, before matching realized outcomes. This fixed mapping avoids optimizing a blend on the evaluation sample.

Score 2000 through October 2009, subject to the same panel and label checks. Use monthly mean squared error (MSE) and rank correlation. The primary contrast is direct Ridge MSE minus tree blend MSE with all factors. Use 10,000 moving-block resamples of six months (seed 42). If the lower 95% endpoint is nonpositive, retain the direct baseline. Gains do not establish new information. P3 includes SD21 and a different transformation of the original features.

**Controlled screening experiment.** Run after historical checks. Cross 6 active shares (5, 10, 20, 50, 80, 100%) with 6 within-family correlations (0, .2, .4, .6, .8, .95). Use the same 100 seeds (0–99) for every cell. Set population signal variance to .05 and noise variance to .95 using the actual coefficient signs and block covariance for each cell. There are 40 predictors in five independent groups of eight and 24 observations per month. Draw activity from a random ordering, with random signs. Repeat the high-correlation dense primary contrast at 1% signal as a sensitivity check.

Measure prediction loss on 120 synthetic months with fixed chronological training, tuning and held-out blocks. Use months 1–59 to train and 61–83 to tune, then refit on 1–83 and score 85–120. One month separates the final training label from the next decision. Compare full features with absolute mean monthly rank IC ≥ .03, absolute ICIR ≥ .20 and a family screen retaining a whole group if any member clears ICIR. Empty sets predict zero. Use the same number of penalties for Ridge, Lasso and Elastic Net. Each seed is a replication. The primary test is ICIR-screened minus full Ridge MSE at 80% active and correlation .8. Require a positive lower bound of a paired 95% interval across seeds for a claim of screening harm. Other cells are descriptive. Synthetic labels carry no trading units.

**Matched risk diagnostic.** Compare the full, no-F15 and no-F91 Ridge portfolios under a common trailing volatility budget. For each formation, use up to 24 *mature* monthly gross spreads per arm, requiring at least 12 valid spreads in each. Target the lowest of their three positive sample volatilities. Each leg has at most one unit and is scaled by target divided by its own trailing volatility. Hold cash during warm-up or if a volatility estimate is unavailable. Recompute traded notional with the prior scaled drift, including entry and liquidation. Use common active and priced months for descriptive comparisons, reporting turnover and net returns. This matches a risk estimate, without guaranteeing equal future risk.

## Results · 2026-12-30

### Fixed-strength screening

The ICIR screen increased Ridge MSE by **0.002533** in the primary cell, from 0.961477 to 0.964009. The paired 95% Student interval was [0.001410, 0.003655] over 100 seeds. At 1% signal the difference was 0.001222 [0.000632, 0.001813]. At 5% signal in the primary cell, screening by family reduced the gap to 0.001497. ICIR screening also increased Lasso and Elastic Net MSE by 0.001319 and 0.001608 respectively.

The table shows 1,000 times the MSE of screened Ridge minus full Ridge at 5% signal. A positive cell favors keeping the full set. Rows give the fraction of truly active predictors. Columns give the within-family correlation.

| Active | 0 | .20 | .40 | .60 | .80 | .95 |
|---|---:|---:|---:|---:|---:|---:|
| 5% | -10.521 | -8.868 | -7.564 | -4.659 | -1.514 | +2.952 |
| 10% | -9.061 | -7.760 | -4.154 | -0.605 | +1.670 | +2.130 |
| 20% | -2.505 | +0.172 | +1.570 | +3.412 | +3.024 | +1.457 |
| 50% | +11.332 | +9.496 | +8.364 | +5.706 | +3.145 | +1.194 |
| 80% | +17.775 | +13.459 | +10.511 | +6.587 | +2.533 | +0.756 |
| 100% | +20.525 | +15.578 | +12.539 | +7.548 | +3.288 | +1.152 |

The sign changes with sparsity. The largest loss from screening occurs in the dense independent corner. In dense designs higher correlation reduced the gap here. Correlation can allow surviving predictors to proxy for omitted ones. The experiment varies covariance and rescales the coefficient vector to keep total signal fixed, so individual effect sizes also change. These are Monte Carlo comparisons under one linear process, with no multiple-comparison correction. They do not tell us where a historical factor lies on this grid.

### Mapping P3 probabilities to returns

On 77,029 priced decisions across 118 months, direct Ridge MSE minus tree blend MSE was −16.18 millionths [−44.30, 18.94]. The exclusion of F15 from both sides of the tree blend changed its MSE by −1.30 millionths [−3.95, 1.99]. The direct forecast stays the baseline. In the logit sensitivity check mean Rank IC rose from .01756 to .02355 with blending, while the direct-minus-blend MSE gap was −1.07 millionths [−25.64, 18.17].

For the six arms within each mapping, use jointly priced months and 10 bp per dollar traded. The tree comparison had 112 such months. Direct, mapped and blended spreads with all factors averaged 153.83, −13.96 and 47.43 bp per month respectively. The logit comparison had 111 months and averaged 148.65, 57.13 and 96.10 bp. The months differ from the main study. This trading diagnostic uses the original unit leg sizes and unverified execution assumptions.

### Equalizing forecast risk

The unit-scale implementation first matched the main historical evaluator for gross spread and turnover in all three arms. An early check caught and removed unintended leg renormalization after price moves. Each prior signed position now drifts by its own realized simple return before the next trade.

There were 100 common active and priced months after warm-up. Spreads are monthly bp per reference unit, with a 10 bp one-way fee. SD is realized monthly gross volatility.

| Ridge | Unit legs | Scaled legs | Mean scaled leg | Scaled traded | Scaled SD |
|---|---:|---:|---:|---:|---:|
| Full | 168.28 | 163.94 | .970 | 1.611 | 7.04% |
| Excluding F15 | 165.86 | 165.93 | .983 | 1.660 | 7.05% |
| Excluding F91 | 144.77 | 142.23 | .983 | 1.679 | 7.20% |

On identical dates, adding F15 changes the average spread by +2.41 bp with unit legs and −2.00 bp with scaled legs. This small, specification-sensitive difference does not justify a trading claim. Turnover, short availability, impact and realized risk remain unmatched. Skipping unpriced months could bias the results. See [the historical study](ROUND2.md) for source limitations.

## Reproduction

Run the historical study with its default fresh output directory and build the [P3 delivery](https://github.com/mengmeng12/information-theoretic-alpha/blob/main/ROUND2.md) first. The historical scripts require authorized local inputs. The controlled experiment and unit tests run entirely on synthetic data. A second run of the controlled experiment using a fresh output directory reproduced the entire summary table byte for byte.

```sh
python -B -m unittest discover -v
python -B overlay.py
python -B risk_match.py
python -B controlled.py --out runs/controlled
```

## Post-review diagnostic · exploratory

The P3 reviewer flagged an attribution problem. Simultaneous removal identifies the whole pipeline effect. The P3 branch also sees SD21, which the Ridge branch lacks. Freeze each existing branch in turn and switch F15 only in the other branch. Use the same equal blend, tree mapping and MSE as above. These additional comparisons were proposed after seeing the primary result. They cannot isolate the value of nonlinearity or upgrade F15.

Starting with F15 in both branches, removing it from P3 alone changed MSE by −1.003 millionths [−3.618, 2.106]. Removing it from Ridge alone changed MSE by −0.294 millionths [−0.772, 0.296]. Starting with F15 absent from both, adding it to P3 alone changed MSE by +1.004 millionths [−2.106, 3.622]. Adding it to Ridge alone changed MSE by +0.296 millionths [−0.293, 0.772]. All four paired intervals include zero.
