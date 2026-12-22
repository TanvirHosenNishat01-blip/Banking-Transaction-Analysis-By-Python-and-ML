# Result and Analysis

## Setup

594,643 transactions; 7,200 fraud labels. Holdout: 50,000 train, 5,000 validation, 10,000 test. Forward validation: 55,000 development rows, 5,483 warm-up, 49,517 OOF (608 frauds).

Six prior-day features, population SD floored at 1, current amount fallback mean, no same-day history. Train-only scaling; KNN validation F1; K-means validation silhouette (2,000 regular / 1,000 fold diagnostic cap), normalized distances and validation 99th percentile. Seed 42. Preserve pandas sample order; use NumPy default_rng for diagnostic sampling. Eleven consecutive day blocks; first 80% of preceding days (rounded down) for fit, remainder for inner validation. Research row IDs are zero-based original CSV positions.

## Computed metrics

| Metric | KNN holdout | KNN OOF | K-means holdout | K-means OOF |
|---|---:|---:|---:|---:|
| N | 10,000 | 49,517 | 10,000 | 49,517 |
| TN | 9,885 | 48,836 | 5,720 | 37,299 |
| FP | 5 | 73 | 4,170 | 11,610 |
| FN | 52 | 258 | 65 | 356 |
| TP | 58 | 350 | 45 | 252 |
| ACCURACY | 99.43% | 99.33% | 57.65% | 75.83% |
| PRECISION | 92.06% | 82.74% | 1.07% | 2.12% |
| RECALL | 52.73% | 57.57% | 40.91% | 41.45% |
| F1 | 67.05% | 67.90% | 2.08% | 4.04% |
| AP | 64.66% | 67.91% | 15.50% | 17.48% |
| ROC_AUC | 86.85% | 89.92% | 50.35% | 53.90% |

## Fold mean ± sample SD

| Metric | KNN | K-means |
|---|---:|---:|
| ACCURACY | 99.38% ± 0.18 pp | 77.92% ± 18.67 pp |
| PRECISION | 85.69% ± 8.47 pp | 3.22% ± 2.21 pp |
| RECALL | 57.72% ± 7.02 pp | 39.17% ± 11.56 pp |
| F1 | 68.49% ± 5.01 pp | 5.70% ± 3.36 pp |
| AP | 65.78% ± 5.44 pp | 23.62% ± 5.28 pp |
| ROC_AUC | 88.98% ± 3.48 pp | 53.73% ± 5.06 pp |

## Selected parameters

KNN k=9; K-means k=2; silhouette=0.7063; threshold=3.5261.

## Interpretation

KNN is a supervised baseline; K-means is an exploratory behavioral anomaly signal with high false-alert burden. Synthetic payment fraud only; no validated hybrid detector or live prediction from editable sample records.

All exports above are generated from the stored predictions, not hardcoded paper metrics. Run `python -m src.experiment` then `python -m src.export_results` to reproduce.
