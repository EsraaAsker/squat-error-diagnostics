# Squat Error Diagnostics

An evidence-driven failure-analysis project for understanding why one rehabilitation-error subtype is harder to detect than another.

## Research question

Why is Squat Error-1 more difficult to classify than Error-2 under the available EMG/IMU representation?

## Analyses included

- Correct versus Error-1 and Correct versus Error-2 comparisons.
- Temporal-third diagnostics using early, middle, and late window order.
- Participant-level Error-1 recall variability.
- Feature-level observability tests with AUC and multiple-testing correction.
- Bilateral sensor and symmetry diagnostics.

## Main evidence

- Correct-versus-Error-1 accuracy: 72.94% ± 3.73%.
- Correct-versus-Error-2 accuracy: 96.09% ± 3.55%.
- Three-class Error-1 recall: 65.88% ± 9.54%.
- Three-class Error-2 recall: 98.85% ± 1.70%.
- The middle temporal third was the weakest diagnostic region for Error-1.

## Reproducibility

The scripts consume stored prediction and feature artifacts. Raw participant data are intentionally excluded.

```bash
python analyze_failure_mechanism.py
python analyze_observability.py
```

## Interpretation policy

The evidence supports a representation/model bottleneck, overlapping feature distributions, and participant-dependent variability. It does not prove intrinsic unobservability, causality, or a stable subject phenotype.

## Outputs

The CSV files contain the diagnostic tables used in the paper preparation workflow. `observability_boxplots.png` is an existing visualization of the feature distributions.

## Disclaimer

This is a research analysis and not a medical diagnostic tool.
