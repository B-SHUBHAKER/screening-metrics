import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

from screenstats import metrics as m

rng = np.random.default_rng(0)


def test_confusion_matches_sklearn():
    t, p = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
    assert np.array_equal(m.confusion(t, p, 3), confusion_matrix(t, p))


def test_wilson_known_value():
    # 8 successes in 10: Wilson 95% interval (0.4902, 0.9433), standard textbook value
    lo, hi = m.wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)


def test_wilson_coverage_near_95_percent():
    p, n, hits = 0.9, 40, 0
    for _ in range(4000):
        lo, hi = m.wilson_interval(rng.binomial(n, p), n)
        hits += lo <= p <= hi
    assert 0.93 < hits / 4000 < 0.97


def test_ppv_falls_with_prevalence():
    assert m.ppv_at_prevalence(0.95, 0.95, 0.5) == pytest.approx(0.95)
    assert m.ppv_at_prevalence(0.95, 0.95, 0.01) == pytest.approx(0.0095 / (0.0095 + 0.0495))


def test_auc_matches_sklearn_with_ties():
    pos, neg = rng.integers(0, 5, 60), rng.integers(0, 4, 90)
    y = np.r_[np.ones(60), np.zeros(90)]
    assert m.auc_mann_whitney(pos, neg) == pytest.approx(roc_auc_score(y, np.r_[pos, neg]))


def test_delong_matches_bootstrap_variance():
    pos, neg = rng.normal(1, 1, 80), rng.normal(0, 1, 120)
    boots = [m.auc_mann_whitney(rng.choice(pos, 80), rng.choice(neg, 120)) for _ in range(3000)]
    assert np.sqrt(m.delong_variance(pos, neg)) == pytest.approx(np.std(boots), rel=0.1)


@pytest.mark.parametrize("w", [None, "linear", "quadratic"])
def test_kappa_matches_sklearn(w):
    t, p = rng.integers(0, 4, 500), np.clip(rng.integers(0, 4, 500) + rng.integers(-1, 2, 500), 0, 3)
    assert m.kappa(m.confusion(t, p, 4), w) == pytest.approx(cohen_kappa_score(t, p, weights=w))


def test_mcnemar_matches_binomial():
    assert m.mcnemar_exact(3, 15) == pytest.approx(stats.binomtest(3, 18, 0.5).pvalue)


def test_calibration_perfect_and_overconfident():
    prob = rng.random(20000)
    assert m.expected_calibration_error(prob, rng.random(20000) < prob) < 0.02
    assert m.expected_calibration_error(np.full(1000, 0.9), np.r_[np.ones(600), np.zeros(400)]) == pytest.approx(0.3)


def test_bootstrap_interval_contains_mean():
    x = rng.normal(5, 2, 200)
    lo, hi = m.bootstrap_ci(np.mean, x)
    assert lo < x.mean() < hi and hi - lo == pytest.approx(2 * 1.96 * 2 / np.sqrt(200), rel=0.15)
