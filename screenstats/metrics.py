"""Statistics for reporting a screening classifier honestly.

Each function states the formula it implements; tests/ checks them against
scikit-learn, scipy, closed forms and simulated coverage.
"""
import numpy as np
from scipy import stats


def confusion(y_true, y_pred, n_classes):
    C = np.zeros((n_classes, n_classes), int)
    np.add.at(C, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return C


def binary_rates(tp, fn, tn, fp):
    """Sensitivity, specificity, PPV, NPV."""
    return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "ppv": tp / (tp + fp), "npv": tn / (tn + fn)}


def wilson_interval(k, n, conf=0.95):
    """Wilson score interval for a proportion k/n (better than p +/- z sqrt(p(1-p)/n) near 0 or 1)."""
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def ppv_at_prevalence(sens, spec, prev):
    """Bayes' rule: positive predictive value when the disease prevalence is prev."""
    return sens * prev / (sens * prev + (1 - spec) * (1 - prev))


def auc_mann_whitney(scores_pos, scores_neg):
    """AUC = P(score of a positive > score of a negative), ties counted as 1/2."""
    sp, sn = np.asarray(scores_pos)[:, None], np.asarray(scores_neg)[None, :]
    return float(((sp > sn) + 0.5 * (sp == sn)).mean())


def delong_variance(scores_pos, scores_neg):
    """DeLong, DeLong and Clarke-Pearson (1988) variance of the empirical AUC."""
    sp, sn = np.asarray(scores_pos)[:, None], np.asarray(scores_neg)[None, :]
    psi = (sp > sn) + 0.5 * (sp == sn)
    v10, v01 = psi.mean(1), psi.mean(0)
    return float(v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01))


def auc_ci(scores_pos, scores_neg, conf=0.95):
    a = auc_mann_whitney(scores_pos, scores_neg)
    se = np.sqrt(delong_variance(scores_pos, scores_neg))
    z = stats.norm.ppf(0.5 + conf / 2)
    return a, max(0.0, a - z * se), min(1.0, a + z * se)


def kappa(C, weights=None):
    """Cohen's kappa from a confusion matrix; weights None, 'linear' or 'quadratic'."""
    C = np.asarray(C, float)
    n = C.shape[0]
    i, j = np.indices((n, n))
    W = {None: (i != j).astype(float), "linear": np.abs(i - j) / (n - 1),
         "quadratic": ((i - j) / (n - 1)) ** 2}[weights]
    E = np.outer(C.sum(1), C.sum(0)) / C.sum()
    return float(1 - (W * C).sum() / (W * E).sum())


def mcnemar_exact(b, c):
    """Exact McNemar test on the discordant pairs b (A right, B wrong) and c (A wrong, B right)."""
    return float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0


def expected_calibration_error(prob, y, n_bins=10):
    """Weighted mean |accuracy - confidence| over equal-width probability bins."""
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - prob[m].mean())
    return float(ece)


def bootstrap_ci(stat, *arrays, n_boot=2000, conf=0.95, seed=0):
    """Percentile bootstrap interval of stat(*arrays), resampling rows together."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = [stat(*(a[idx] for a in arrays)) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.percentile(vals, [50 * (1 - conf), 50 * (1 + conf)])
    return float(lo), float(hi)
