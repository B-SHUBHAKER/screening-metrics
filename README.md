# Screening metrics

[![tests](https://github.com/B-SHUBHAKER/screening-metrics/actions/workflows/tests.yml/badge.svg)](https://github.com/B-SHUBHAKER/screening-metrics/actions/workflows/tests.yml)

Statistics for reporting a diagnostic or screening classifier honestly: not just
accuracy, but intervals, prevalence and agreement. Each function is checked against
scikit-learn, scipy, closed forms or simulated coverage.

| Function | What it gives | Check |
|---|---|---|
| `confusion`, `binary_rates` | sensitivity, specificity, PPV, NPV | scikit-learn |
| `wilson_interval` | interval for a proportion that behaves near 0 and 1 | textbook value for 8/10; 95% coverage in simulation |
| `ppv_at_prevalence` | positive predictive value at a given prevalence (Bayes) | closed form |
| `auc_mann_whitney` | AUC as P(positive scores higher), ties = 1/2 | `roc_auc_score` |
| `delong_variance`, `auc_ci` | DeLong (1988) standard error and interval for AUC | bootstrap standard error, within 10% |
| `kappa` | Cohen's kappa, linear or quadratic weights | `cohen_kappa_score` |
| `mcnemar_exact` | paired comparison of two classifiers | `scipy.stats.binomtest` |
| `expected_calibration_error` | are predicted probabilities trustworthy? | perfectly calibrated and overconfident cases |
| `bootstrap_ci` | percentile bootstrap for any statistic | normal-theory width |

## Why it matters

A classifier that calls every case "normal" scores 90% accuracy when 90% of cases
are normal, and finds no disease. Sensitivity per class, intervals and the
prevalence the model will meet are what a clinician needs.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
```

Study notes: [STUDY_REPORT.md](STUDY_REPORT.md). MIT licence.
