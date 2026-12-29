# P4 · Dynamic Alpha Combination

When does screening out individually weak signals hurt a joint forecast?

**Synthetic panel · 2026-12-29**

With dense, highly correlated weak signals, the interval for the difference in mean squared error included zero. Correcting the penalty for a duplicated feature preserved Ridge predictions.

[Results and reproduction steps](RESULTS.md) · [Research plan](PLAN.md) · [Cross-project review](https://github.com/mengmeng12/alpha-research-inputs/blob/main/REVIEW.md)

[Data contract](https://github.com/mengmeng12/alpha-research-inputs/blob/main/CONTRACT.md) · [Study protocol](https://github.com/mengmeng12/alpha-research-inputs/blob/main/PROTOCOL.md) · [Research hub](https://github.com/mengmeng12/alpha-research-inputs)

## Run the tests

We used Python 3.13.5 with the versions in [requirements.txt](requirements.txt). The script generates the entire panel locally.

```sh
python -B -m unittest discover -v
```
