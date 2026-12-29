# P4 · Dynamic alpha combination

When does screening individual factors discard information that a joint forecast can use?

## Study design

Simulate sparse strong signals, dense weak signals and pure noise at different levels of collinearity. Hold the seed, observations, training schedule and tuning budget fixed. Refit Ridge and Lasso on the full set, after ICIR screening and after dropping a feature or a family. Compare with zero, equal weighting, historical IC or ICIR weights and ordinary least squares. Use nested chronological validation. Estimate scaling, screens and weights on training windows only. Hold cash when no feature survives.

## Evaluation and stopping rules

For factor ablation, the primary metric is mean monthly out-of-sample MSE after removal minus full-model MSE. Use contiguous blocks of months. Withhold claims of incremental value if the 95% lower bound is at or below zero. Report errors relative to zero forecasts, rank IC, weight stability and net returns under common risk and turnover budgets. A trading application requires better net returns.

Use cooperative-game Shapley values to allocate error reductions across feature orderings. Separately measure the loss from removing F15 from the full set. As a negative control, replace one standardized column with two copies divided by √2. Fix the penalty. Pause attribution if the Ridge predictions differ beyond the stated tolerance.

## Dependencies

Freeze the historical monthly design before review. Use 1990–2009 for development and the previously seen 2010–2017 period for review only. Match P1 features, availability and separate labels by security and decision time. Then ingest P3’s out-of-sample quintile probabilities and controls. Calibrate returns on mature labels only. P2 supplies costs separately. Send P5 monthly expected returns, units, uncertainty, forecast availability, entry, exit, label maturity, training cutoff and model version for monthly diagnostics only.
