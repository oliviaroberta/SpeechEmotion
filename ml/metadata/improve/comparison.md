# Improve: classifier and encoder comparison (speaker-grouped 5-fold CV, 5-class, dev data only)

| Method | CV accuracy (mean ± sd) | CV macro-F1 (mean ± sd) | RAVDESS acc | CREMA-D acc | Per-class F1 (neutral, happy, sad, angry, surprised) |
|---|---|---|---|---|---|
| Baseline: LR on layer average (shipped) | 78.5 ± 1.6 | 77.8 ± 2.8 | 69.8 | 80.3 | 0.76, 0.75, 0.78, 0.85, 0.76 |
| (a) LR on mean + std across layers | 79.3 ± 1.4 | 78.7 ± 1.6 | 70.5 | 81.2 | 0.76, 0.76, 0.79, 0.86, 0.77 |
| (b) LR on top-3 layers (chosen inside training folds) | 79.5 ± 1.8 | 78.3 ± 1.5 | 70.7 | 81.4 | 0.78, 0.77, 0.79, 0.85, 0.74 |
| (c) MLP, 1 hidden layer, dropout 0.3 | 77.9 ± 1.6 | 76.9 ± 1.8 | 70.8 | 79.4 | 0.74, 0.75, 0.77, 0.86, 0.75 |
| (d) learned per-layer weights + linear | 77.8 ± 1.1 | 76.4 ± 0.6 | 66.6 | 80.2 | 0.75, 0.74, 0.77, 0.86, 0.70 |
| HuBERT-base encoder (int8, conv fp32), baseline LR | 80.3 ± 1.3 | 79.7 ± 1.4 | 71.1 | 82.3 | 0.78, 0.78, 0.79, 0.87, 0.76 |

Methods (b), (c) and (d) choose their settings on inner splits of the training folds. (b) selects layers inside each training fold; (c) and (d) early-stop on an inner validation fold drawn from the training speakers.

## Uncertainty threshold (shipped classifier, out-of-fold predictions)

| Threshold | Wrong predictions flagged | Correct predictions flagged | Answers kept | Accuracy of kept answers |
|---|---|---|---|---|
| 0.50 | 10.3% | 1.8% | 96.4% | 80.0% |
| 0.55 | 19.4% | 3.8% | 92.9% | 81.3% |
| **0.60 (chosen)** | **28.1%** | **6.2%** | **89.1%** | **82.6%** |
| 0.65 | 36.0% | 8.6% | 85.5% | 83.9% |
| 0.70 | 43.5% | 11.2% | 81.9% | 85.1% |

Reference accuracy with no flagging: 78.5%. The goal of flagging most wrong predictions while keeping most correct ones was not reachable: at 0.70 only 43.5% of wrong predictions are flagged.
