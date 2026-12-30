"""Fixed population signal strength with paired designs. No market data."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.linear_model import enet_path
from threadpoolctl import threadpool_limits

P = 40
ACTIVE = (2, 4, 8, 20, 32, 40)
CORR = (0., .2, .4, .6, .8, .95)
MODELS = ("ridge", "lasso", "elastic")
SCREENS = ("full", "ic", "icir", "family")
GRID = np.geomspace(.15, .003, 7)
RIDGE = np.geomspace(100., .01, 7)


def population_variance(beta, rho):
    return (1-rho) * (beta @ beta) + rho * np.sum(beta.reshape(-1, 8).sum(1)**2)


def draw(seed, rho, k, strength=.05):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((120, 24, P//8))
    x = np.sqrt(rho)*common.repeat(8, axis=2)
    x += np.sqrt(1-rho)*rng.standard_normal(x.shape)
    b = rng.choice([-1., 1.], P)
    b[rng.permutation(P)[k:]] = 0
    b *= np.sqrt(strength/population_variance(b, rho))
    y = x @ b + np.sqrt(1-strength)*rng.standard_normal(x.shape[:2])
    return x, y, b


def fold(x, y, end, start, stop):
    # Input is continuous. Ranks have no ties almost surely.
    def ranks(a):
        return a.argsort(axis=1).argsort(axis=1) - (a.shape[1]-1)/2

    a, z = x[:end], y[:end]
    r, s = ranks(a), ranks(z)
    ic = (r * s[:, :, None]).sum(1) / (s*s).sum(1)[:, None]
    avg = np.abs(ic.mean(0))
    selected = avg >= .20*ic.std(0, ddof=1)
    masks = (np.ones(P, bool), avg >= .03, selected,
             selected.reshape(-1, 8).any(1).repeat(8))
    train = a.reshape(-1, P)
    test = x[start:stop].reshape(-1, P)
    center, scale = train.mean(0), train.std(0)
    return ((train-center)/scale, z.ravel(), (test-center)/scale,
            y[start:stop].ravel(), masks)


def errors(data):
    a, z, b, target, masks = data
    losses = np.empty((len(SCREENS), len(MODELS), len(GRID)))
    for j, mask in enumerate(masks):
        if not mask.any():
            losses[j] = (target**2).mean()
            continue
        X, Y = np.asfortranarray(a[:, mask]), b[:, mask]
        gram, rhs = X.T @ X, X.T @ z
        penalty = RIDGE[:, None, None]*len(z)*np.eye(mask.sum())
        coefs = np.linalg.solve(gram+penalty, np.broadcast_to(rhs, (len(GRID), len(rhs)))[..., None])
        losses[j, 0] = ((Y @ coefs[..., 0].T - target[:, None])**2).mean(0)
        for m, ratio in enumerate((1., .5), 1):
            _, beta, _ = enet_path(X, z, l1_ratio=ratio, alphas=GRID,
                                   precompute=gram, Xy=rhs, tol=1e-6, max_iter=10000)
            losses[j, m] = ((Y @ beta - target[:, None])**2).mean(0)
    return losses


def trial(seed, rho, k, strength=.05):
    x, y, _ = draw(seed, rho, k, strength)
    chosen = errors(fold(x, y, 59, 60, 83)).argmin(2)
    score = errors(fold(x, y, 83, 84, 120))
    return np.take_along_axis(score, chosen[..., None], 2)[..., 0]


def replicate(seed):
    with threadpool_limits(limits=1):
        return np.stack([trial(seed, rho, k) for k in ACTIVE for rho in CORR] +
                        [trial(seed, .8, 32, .01)])


def summarize(all_scores):
    designs = [(k, rho, .05) for k in ACTIVE for rho in CORR] + [(32, .8, .01)]
    for (k, rho, strength), scores in zip(designs, all_scores.transpose(1, 0, 2, 3), strict=True):
        for j, screen in enumerate(SCREENS):
            for m, model in enumerate(MODELS):
                loss = scores[:, j, m]
                gap = loss - scores[:, 0, m]
                avg = gap.mean()
                radius = t.ppf(.975, len(gap)-1)*gap.std(ddof=1)/np.sqrt(len(gap))
                yield (strength, k/P, rho, model, screen, loss.mean(), avg,
                       avg-radius, avg+radius)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "runs" / "controlled")
    out = parser.parse_args().out
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    with ProcessPoolExecutor(max_workers=4) as pool:
        panel = np.stack(list(pool.map(replicate, range(100))))
    out.mkdir(parents=True)
    with (out / "screening.csv").open("w", newline="") as f:
        report = csv.writer(f)
        report.writerow(("r2", "active", "rho", "model", "screen", "mse", "gap", "lo", "hi"))
        for row in summarize(panel):
            report.writerow(row)
            if row[1:5] == (.8, .8, "ridge", "icir"):
                print("primary" if row[0] == .05 else "sensitivity", row)
    print("replications, designs, screens, models", panel.shape)
