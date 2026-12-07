# Squat Error Diagnostics

![tests](https://github.com/EsraaAsker/squat-error-diagnostics/actions/workflows/tests.yml/badge.svg)

An evidence-driven failure analysis of why one rehabilitation-error subtype is much harder to
classify than the other, using EMG/IMU window features from the KneE-PAD squat recordings.

## Research question

Why is Squat Error-1 more difficult to classify than Error-2 under the available EMG/IMU
representation?

## Main evidence

| Comparison | Result |
| --- | --- |
| Correct vs Error-1 accuracy | 72.94% +/- 3.73% |
| Correct vs Error-2 accuracy | 96.09% +/- 3.55% |
| Three-class Error-1 recall | 65.88% +/- 9.54% |
| Three-class Error-2 recall | 98.85% +/- 1.70% |

The gap survives every diagnostic in this repository: the middle temporal third of each window
is the weakest region for Error-1, Error-1 recall varies strongly between participants, and the
per-feature observability tests show heavy distribution overlap rather than a single separable
cue.

## What the analyses do

- **Correct vs Error-1 and Correct vs Error-2 comparisons** from the stored outer-fold
  predictions, collapsed to trial level before scoring.
- **Temporal-third diagnostics** using the ordered segment index inside each trial (early,
  middle, late). This is an order-based split, not a validated descent/bottom/ascent phase
  segmentation, and the code says so in its manifest.
- **Participant-level Error-1 recall variability**, one row per participant.
- **Feature-level observability tests** with AUC and Benjamini-Hochberg correction
  (`feature_tests_trial_level.csv`).
- **Bilateral sensor and symmetry diagnostics** over the stored feature tables.

## Repository contents

| Path | What it is |
| --- | --- |
| `analyze_failure_mechanism.py` | Error direction, wrong-to-correct decomposition, temporal thirds, participant variability. |
| `analyze_observability.py` | Feature-level AUC tests, symmetry and sensor-placement diagnostics, boxplots. |
| `temporal_thirds_segment_diagnostics.csv` | Segment accuracy and wrong-class recall per temporal third. |
| `feature_tests_trial_level.csv` | Trial-level Mann-Whitney tests per feature, with BH q-values. |
| `error1_subject_variability.csv` | Error-1 recall and mean wrong-class probability per participant. |
| `observability_boxplots.png` | Feature distributions behind the observability tests. |

## Reproducing

The scripts read the derived prediction and feature artifacts, which are not redistributed here
because they are built from participant recordings. Point `SQUAT_ROOT` at the directory that
holds `reference_latest/`, `package/` and `results/`:

```bash
pip install -r requirements.txt
export SQUAT_ROOT=/path/to/squat_experiments   # Windows: set SQUAT_ROOT=...
python analyze_failure_mechanism.py
python analyze_observability.py
```

If the directory is missing, each script stops with a message naming the variable instead of
failing deep inside a pandas call. Every script also writes its outputs under
`$SQUAT_ROOT/results/`, so the committed CSVs here can be regenerated without touching the
repository.

## Tests

```bash
python -m pytest -q
```

The suite parses every script, checks that no script hardcodes an absolute home directory, and
pins the claims made above: three temporal regions per class, Error-1 weakest in the middle
third, BH q-values never below their p-values, and one variability row per participant. CI runs
on every push.

## Interpretation policy

The evidence supports a representation/model bottleneck, overlapping feature distributions, and
participant-dependent variability. It does not prove intrinsic unobservability, causality, or a
stable subject phenotype.

## Related repositories

- [kneepad-correct-wrong-classification](https://github.com/EsraaAsker/kneepad-correct-wrong-classification)
  produces the fold predictions analysed here.
- [rehabilitation-ml-dashboard](https://github.com/EsraaAsker/rehabilitation-ml-dashboard) shows
  the model comparison and confusion matrices interactively.
- [time-series-leakage-audit](https://github.com/EsraaAsker/time-series-leakage-audit) documents
  the evaluation-protocol checks behind these numbers.

## Disclaimer

This is a research analysis, not a medical diagnostic tool.
