# Study report: screening metrics

## Proportions and intervals
Sensitivity = TP / (TP + FN); specificity = TN / (TN + FP). Each is a proportion
estimated from a finite test set, so report an interval. The Wald interval
`p +/- z sqrt(p(1-p)/n)` breaks near 0 or 1 (it can give [1, 1] for 10/10); the Wilson
interval does not, and its coverage stays close to the nominal 95% (tested).

## Prevalence
PPV depends on how common the disease is: with 95% sensitivity and specificity, PPV
is 95% at 50% prevalence but about 16% at 1%. Always state the prevalence of the
test set and of the intended use.

## AUC and DeLong
AUC is the probability that a random positive outscores a random negative
(Mann-Whitney). DeLong's method gives its variance from per-case "placement values"
without resampling; the bootstrap agrees (tested).

## Agreement for ordered grades
For grades (normal < low grade < high grade), quadratic-weighted kappa penalises a
two-grade miss four times as much as a one-grade miss. Kappa corrects for chance
agreement; raw accuracy does not.

## Comparing two models
On the same test cases the errors are paired: use McNemar on the discordant pairs,
not two independent intervals.

## Calibration
A model saying "0.9" should be right 90% of the time. ECE averages the gap between
confidence and accuracy over bins.

## Questions to be ready for
1. Why can a model with higher AUC have lower sensitivity at the operating point?
2. When does the bootstrap underestimate uncertainty? (Correlated samples, e.g. several images per patient.)
3. Why report per-class sensitivity rather than macro-F1 alone for screening?
4. How would you choose an operating threshold for a screening programme?
