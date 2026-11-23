"""Statistics shared by the analysis scripts: AUROC, bootstrap CIs, paired differences, a Newton logit and the ideal
abstention rule. numpy / scipy only."""

import warnings

import numpy as np
from scipy.stats import rankdata


def auroc(y, s):
    """Rank-based AUROC of score s for binary y (ties averaged); NaN when only one class is present."""
    y, s = np.asarray(y), np.asarray(s)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def roc_auc(y, s):
    """sklearn's trapezoidal ROC AUC; NaN when only one class is present. Equal to auroc up to ~1e-16: used where
    stored full-precision outputs (vectors.pt, phase4_instruct*.csv) were computed with it."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def softmax_rows(z):
    """Row-wise softmax of a 2-D array."""
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p


# ---- bootstrap ---------------------------------------------------------------------------------------------------

def bootstrap(stat, n, reps, rng):
    """95% percentile CI of stat(index array) -> dict of floats, over `reps` item resamples drawn one at a time from
    rng. Returns (lo, hi) arrays in stat's key order; NaN draws are ignored."""
    draws = np.array([list(stat(rng.integers(0, n, n)).values()) for _ in range(reps)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns: measures the run does not have
        return np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)


def resamples(n, reps=1000, seed=0):
    """reps x n matrix of item resamples (one draw from a fresh rng)."""
    return np.random.default_rng(seed).integers(0, n, (reps, n))


def mean_ci(d, reps=1000, seed=0):
    """Mean of d and its bootstrap 95% CI: (mean, lo, hi)."""
    lo, hi = np.quantile(d[resamples(len(d), reps, seed)].mean(1), [0.025, 0.975])
    return d.mean(), lo, hi


def ci_columns(point, lo, hi, prefix=""):
    """{name: point, name_lo, name_hi} per measure, in point's order (name = prefix + key)."""
    out = {}
    for (k, v), l, h in zip(point.items(), lo, hi):
        out.update({prefix + k: v, f"{prefix}{k}_lo": l, f"{prefix}{k}_hi": h})
    return out


def with_ci(measures, t, reps, rng):
    """measures(t) and its bootstrap CI over the rows of item table t: (point, lo, hi)."""
    return measures(t), *bootstrap(lambda i: measures(t.iloc[i]), len(t), reps, rng)


def paired_diff(measures, ta, tb, reps, rng):
    """measures(tb) - measures(ta) on the same items, paired bootstrap CI (both tables resampled alike)."""
    delta = lambda i: {k: vb - va for (k, va), vb in zip(measures(ta.iloc[i]).items(), measures(tb.iloc[i]).values())}
    return delta(np.arange(len(ta))), *bootstrap(delta, len(ta), reps, rng)


# ---- models and rules ----------------------------------------------------------------------------------------------

def logit_newton(X, y, ridge=0.0, max_iter=100, tol=1e-10):
    """Logit MLE by Newton-Raphson (fast enough for bootstraps): (params, converged)."""
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-X @ b))
        hess = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(hess + ridge * np.eye(len(b)) if ridge else hess, X.T @ (y - p))
        b += step
        if np.abs(step).max() < tol:
            return b, True
    return b, False


def logit_loglik(X, y, b):
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-15, 1 - 1e-15)
    return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def ideal_abstention(score, k, draws=100, seed=0):
    """(draws, n) masks of the ideal rule: abstain on the k lowest-score items, ties broken at random."""
    key = rankdata(score, method="dense")[None, :] + np.random.default_rng(seed).random((draws, len(score)))
    ideal = np.zeros((draws, len(score)), bool)
    np.put_along_axis(ideal, np.argsort(key, 1)[:, :k], True, 1)
    return ideal


def abstain_delta(ab, wrong):
    """P(abstain | wrong) - P(abstain | right); ab may carry leading axes (one rule per row)."""
    return ab[..., wrong].mean(-1) - ab[..., ~wrong].mean(-1)


def efficiency(score, correct, ab, draws=100):
    """Delta observed / Delta ideal (READOUT-SPEC Exp 1): how much of the score's selectivity abstention uses."""
    wrong = correct == 0
    return abstain_delta(ab, wrong) / abstain_delta(ideal_abstention(score, int(ab.sum()), draws), wrong).mean()


def mediation(X, M, Y):
    """Mediation paths with every variable standardised over rows: c from Y ~ X; a from M ~ X; c' and b from
    Y ~ X + M (OLS with intercept); share = a * b / c. NaN where a variable is constant."""
    X, M, Y = (np.asarray(v, float).ravel() for v in (X, M, Y))
    if min(X.std(), M.std(), Y.std()) == 0:
        return dict(a=np.nan, b=np.nan, c=np.nan, c_prime=np.nan, share=np.nan)
    X, M, Y = ((v - v.mean()) / v.std() for v in (X, M, Y))
    ols = lambda y, *xs: np.linalg.lstsq(np.column_stack([np.ones(len(y)), *xs]), y, rcond=None)[0][1:]
    (c,), (a,), (cp, b) = ols(Y, X), ols(M, X), ols(Y, X, M)
    return dict(a=a, b=b, c=c, c_prime=cp, share=a * b / c)


def mediation_ci(X, M, Y, reps=1000, seed=0):
    """mediation over (items, doses) arrays and its bootstrap 95% CI over items (rows rebuilt and re-standardised
    per resample): (point dict, lo, hi)."""
    X, M, Y = (np.asarray(v, float) for v in (X, M, Y))
    draws = np.array([list(mediation(X[i], M[i], Y[i]).values()) for i in resamples(len(X), reps, seed)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns: a constant variable in every draw
        return mediation(X, M, Y), np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)
