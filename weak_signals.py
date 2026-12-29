"""Standalone synthetic comparison. No files read or written."""
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import lasso_path
from threadpoolctl import threadpool_limits

SEED = 42
MONTHS, N, P = 120, 24, 48
GRID = {"ridge": np.logspace(3, -3, 9), "lasso": np.logspace(0, -3, 9)}
CASES = {"sparse": 0.30, "dense": 0.03, "noise": 0.0}


def panel(case, rho):
    """Use common random numbers across all six scenarios."""
    rng = np.random.default_rng(SEED)
    common = rng.normal(size=(MONTHS, N, P // 8))
    x = np.sqrt(rho) * common.repeat(8, axis=2)
    x += np.sqrt(1 - rho) * rng.normal(size=x.shape)
    beta = rng.choice([-1.0, 1.0], P)
    if case == "sparse":
        beta[2:] = 0
    variance = (1 - rho) * (beta @ beta) + rho * np.sum(beta.reshape(-1, 8).sum(1)**2)
    share = CASES[case]
    y = np.sqrt(share / variance) * (x @ beta)
    y += np.sqrt(1 - share) * rng.normal(size=y.shape)
    return x, y


def ic_filter(x, y):
    """Absolute mean monthly rank IC divided by sample standard deviation."""
    a = rankdata(x, axis=1) - (x.shape[1] + 1) / 2
    b = rankdata(y, axis=1) - (y.shape[1] + 1) / 2
    # Continuous simulations have no ties.
    ic = (a * b[:, :, None]).sum(1) / (b**2).sum(1)[:, None]
    return np.abs(ic.mean(0)) >= 0.20 * ic.std(0, ddof=1)


def prepare(x, y, start, screened):
    # A label for month t matures after the decision at t+1.
    hist, target = x[:start - 1], y[:start - 1]
    keep = ic_filter(hist, target) if screened else np.ones(x.shape[-1], bool)
    train = hist.reshape(-1, x.shape[-1])[:, keep]
    test = x[start:start + 12].reshape(-1, x.shape[-1])[:, keep]
    center, scale = train.mean(0), train.std(0)
    return (train - center) / scale, target.ravel(), (test - center) / scale


def path(model, a, y, b, grid):
    if a.shape[1] == 0:
        return np.zeros((b.shape[0], len(grid)))
    if model == "ridge":
        gram = a.T @ a / len(y)
        rhs = a.T @ y / len(y)
        eye = np.eye(len(rhs))
        coef = np.column_stack([np.linalg.solve(gram + lam * eye, rhs) for lam in grid])
    else:
        _, coef, _ = lasso_path(a, y, alphas=grid, tol=1e-8, max_iter=10000)
    return b @ coef


def duplicate(x, scaled):
    scale = np.sqrt(2) if scaled else 1
    return np.column_stack((x[:, 0] / scale, x[:, 0] / scale, x[:, 1:]))


def fit_year(x, y, start, screened):
    # Two nested, expanding validation years. Last validation target is mature.
    losses = {name: np.zeros(len(grid)) for name, grid in GRID.items()}
    for v in (start - 25, start - 13):
        a, z, b = prepare(x, y, v, screened)
        for name, grid in GRID.items():
            pred = path(name, a, z, b, grid)
            losses[name] += ((pred - y[v:v + 12].reshape(-1, 1))**2).mean(0)
    a, z, b = prepare(x, y, start, screened)
    output = {}
    for name, grid in GRID.items():
        best = [grid[losses[name].argmin()]]
        pred = path(name, a, z, b, best)
        output[name] = pred.reshape(12, N)
        if name == "ridge" and not screened:
            for scaled in (False, True):
                copy = path(name, duplicate(a, scaled), z, duplicate(b, scaled), best)
                output[scaled] = np.max(np.abs(copy - pred))
            if not output[True] <= 1e-10:
                raise AssertionError("Corrected duplicate changed Ridge predictions")
    return output, a.shape[1]


def interval(diff):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(len(diff) - 5, size=(2000, len(diff) // 6))
    indices = starts[:, :, None] + np.arange(6)
    return np.quantile(diff[indices].mean((1, 2)), [0.025, 0.975])


def evaluate(case, rho):
    x, y = panel(case, rho)
    mse = {}
    errors, counts = [], []
    for screen in (False, True):
        years = []
        for start in range(60, MONTHS, 12):
            forecasts, k = fit_year(x, y, start, screen)
            years.append(forecasts)
            if screen:
                counts.append(k)
            else:
                errors.append([forecasts[False], forecasts[True]])
        for model in GRID:
            pred = np.concatenate([year[model] for year in years])
            mse[screen, model] = ((pred - y[60:])**2).mean(1)
    zero = np.mean(y[60:]**2)
    rel = [v.mean() / zero for v in mse.values()]
    diff = mse[False, "lasso"] - mse[False, "ridge"]
    print(case, rho, "zero MSE, relative R L Rs Ls:", np.round([zero] + rel, 6),
          "kept:", counts, "max naive, corrected:", np.max(errors, axis=0))
    if case == "dense" and rho == 0.8:
        print("primary L - R:", diff.mean(), "95%:", interval(diff))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for scenario in CASES:
            for correlation in (0.0, 0.8):
                evaluate(scenario, correlation)
