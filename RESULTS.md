# P4 · First weak-signal simulation

**2026-12-29 · The primary comparison did not establish a Ridge advantage.** With dense weak signals and high within-group correlation, the 60-month mean MSE difference (Lasso minus Ridge) was −0.001800 with a 95% interval of [−0.010136, 0.005414]. Both full models beat the zero forecast in this run.

## Pre-run specification

Compare full-set Lasso and Ridge on the high-correlation, dense weak-signal panel. Resample paired monthly differences 2,000 times using moving blocks of 6 months. Claim a Ridge advantage only if the lower 95% bound exceeds zero. Other scenarios and screening costs are descriptive. Use seed 42, dimensionless synthetic labels and a zero forecast. This trial models no trading costs or positions. Stop attribution if the maximum absolute Ridge prediction change after correcting duplicate columns exceeds 1e-10 at a fixed penalty.

## Results

Model columns show MSE divided by the zero forecast’s MSE for that scenario. Values below 1 indicate improvement. Screening cost equals screened relative MSE minus full-set relative MSE, computed before rounding. Positive values mean screening hurt performance.

| Scenario | Within-group correlation | Zero MSE | Ridge | Lasso | Screened Ridge | Screened Lasso | Ridge screening cost | Lasso screening cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse strong | 0 | 1.007753 | 0.684586 | 0.671697 | 0.672049 | 0.670916 | −0.01254 | −0.00078 |
| Sparse strong | 0.8 | 1.007753 | 0.683272 | 0.671707 | 0.669992 | 0.671804 | −0.01328 | +0.00010 |
| Dense weak | 0 | 0.949935 | 0.989228 | 0.993306 | 0.994675 | 0.997030 | +0.00545 | +0.00372 |
| Dense weak | 0.8 | 0.960699 | 0.972464 | 0.970590 | 0.969675 | 0.970180 | −0.00279 | −0.00041 |
| Pure noise | 0 | 0.957496 | 1.000002 | 1.000000 | 1.000083 | 1.000000 | +0.00008 | 0.00000 |
| Pure noise | 0.8 | 0.957496 | 0.999866 | 1.000247 | 1.000126 | 1.000312 | +0.00026 | +0.00006 |

For dense weak signals the cost of screening changed sign across correlation settings. Even pure noise produced values just below 1, illustrating why small gains in one run are inconclusive.

## Methods and reproduction

- Each scenario has 120 synthetic months, 24 rows per month and 48 Gaussian features. Each group of 8 features shares a shock. The scenarios use common random numbers. Only the first two columns carry signal in the sparse case. All columns carry signal in the dense case. We normalize by theoretical variance so that signal accounts for 30%, 3% or 0% of label variance. The two sparse coefficients have opposite signs, so the common shock cancels and the normalized labels coincide across correlation settings.
- Use the first 60 months for initial training and validation and predict the remaining 60 months with annual expanding windows. Month t’s label matures after the decision in t+1. Leave a one-month gap for every fit. Validate on the two latest fully mature 12-month windows. Within each training window, screen on absolute monthly rank ICIR ≥ 0.20 and standardize on training data. Predict zero for an empty set. Both models omit the intercept. Test 9 log-spaced penalties per model per window, from 1000 to 0.001 for Ridge and 1 to 0.001 for Lasso. Minimize mean validation MSE.
- Duplicating the first feature lets Ridge split its coefficient and halve its squared penalty. Holding the selected full-model penalty fixed, raw duplication changed predictions by up to 0.08294. Dividing both standardized copies by √2 reduced the maximum difference below 4.67 × 10⁻¹⁵. The negative control passed.
- The environment used NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1 and threadpoolctl 3.5.0. Five tests passed, covering label maturity, isolation of future features, duplication, rank screening and the empty set.

```sh
python -B -m unittest -v test_weak_signals
python -B weak_signals.py
```

## Limits

The simulation uses one seed, static coefficients and independent monthly shocks. The block interval measures uncertainty within this forecast path. Signal strength varies with sparsity, so their effects cannot be separated. Shapley allocation, historical F15 removal and trading tests remain pending. Next, hold signal strength fixed and vary sparsity and correlation across seeds to check whether the screening costs persist.
