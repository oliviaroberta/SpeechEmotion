# ML Results Summary

## Dataset and Split

RAVDESS speech recordings were split by actor to avoid speaker overlap: actors 01-16 were used for training, actors 17-20 for validation-based model selection, and actors 21-24 were reserved for one final held-out evaluation.

## Preprocessing and Features

Recordings were converted to mono by arithmetic stereo averaging where needed, resampled to 16 kHz with `soxr_hq`, silence-trimmed at `top_db=40`, and padded or maximum-energy cropped to 56,000 samples (3.5 seconds). Log-Mel features used 64 Mel bands and 219 frames. Per-Mel-band normalization statistics were fitted on training data only.

## Model Selection

The following validation-only alternatives were considered: baseline SVM, tuned SVM, original CNN, regularized/augmented CNN, and frozen Wav2Vec2 transfer classifier. The reduced-regularization/no-dropout CNN was selected before the held-out test split was opened.

Selected-model validation performance on actors 17-20 was 55.4167% accuracy, 56.6406% balanced accuracy, and 0.536975 macro F1.

## Final Held-Out Test Result

The frozen selected CNN was evaluated once on actors 21-24. It achieved 46.6667% accuracy, 47.2656% balanced accuracy, 0.451797 macro precision, 0.472656 macro recall, and 0.419553 macro F1. Weighted F1 was 0.421437.

The strongest emotion-level result was surprised (F1 0.800000). Angry and calm were also comparatively reliable (F1 0.586957 and 0.586207). Sad (F1 0.105263) and happy (F1 0.156863) were the weakest. The test result is lower than the validation result, indicating limited generalization to the held-out speakers.

No model retraining, tuning, threshold adjustment, model selection, or alternative-model test evaluation was performed after opening the final test split.

## Retraining and model change (retrain branch)

This section records the second model search. The deployed model stayed the same until this change. The reduced-regularisation CNN is still available with `SER_MODEL=cnn`.

### How the candidates were chosen

- **Data:** RAVDESS actors 01–20 only (1,200 clips). Five actor-grouped folds: each fold tests on four actors, uses four others for early stopping, and trains on the remaining twelve. Actors 21–24 were not used for any selection or tuning.
- **CNN search (5 folds):** the current recipe (C0), augmentation with SpecAugment and dropout under global normalisation (C1), and the same under per-utterance normalisation (C2). The learning rate (3e-3) was chosen on fold 0's validation actors. The CNN did not beat the current recipe under the budget, and the augmented models were still improving at the 60-epoch cap.
- **Wav2Vec2 search (5 folds, frozen encoder):** three pooling variants were scored on the same folds. The **average of the 13 layers' time-means** scored best. This pooling was **selected on the CV folds**, so its CV score carries a small selection optimism.
- **Test set:** actors 21–24 were scored **once**, for the final classifier only. This was a second opening of the test set; the first was for the deployed CNN. The result is in `ml/metadata/retrain/final_test_result.json`, and a guard file stops a repeat run.

### Comparison (5-fold actor-grouped CV on actors 01–20 unless stated)

| Model | CV accuracy (mean ± sd) | CV macro-F1 (mean ± sd) | Size | Notes |
|---|---|---|---|---|
| Deployed CNN (reduced regularisation) | 55.4% validation, 46.7% test | 0.54 val, 0.42 test | 0.4 MB | Trained on actors 01–16; test actors 21–24 |
| CNN C0 (current recipe, lr 3e-3) | 44.7% ± 10.6 | 42.6% ± 12.0 | 0.4 MB | Two folds stopped early in the plateau |
| CNN C1 (augmentation + SpecAugment + dropout, global) | 29.4% ± 10.8 | 24.4% ± 10.6 | 0.4 MB | Undertrained at 60 epochs |
| CNN C2 (same, per-utterance) | 25.9% ± 5.4 | 21.3% ± 5.8 | 0.4 MB | Undertrained at 60 epochs |
| Wav2Vec2 frozen, last layer mean+std, logistic regression | 54.5% ± 4.1 | 53.8% ± 4.4 | 378 MB fp32 | |
| Wav2Vec2 frozen, layer 6 mean, logistic regression | 63.8% ± 3.6 | 63.5% ± 3.0 | 378 MB fp32 | |
| **Wav2Vec2 frozen, average of 13 layers, logistic regression (fp32)** | **66.8% ± 6.2** | **67.0% ± 5.7** | 378 MB | Training-path reference |
| Same, fp16 encoder | 66.8% ± 6.2 | 67.0% ± 5.7 | 189 MB | No measurable loss |
| Same, int8 with conv front-end fp32 (**shipped**) | 65.0% ± 6.7 | 64.5% ± 6.5 | 123 MB | −1.75 points vs fp32 |
| Same, int8 default dynamic quantisation | 57.4% ± 6.3 | 56.3% ± 7.0 | 95 MB | −7.3 points vs fp32; rejected |

**Final model, one evaluation on actors 21–24 (240 clips):** 8-class accuracy **72.9%**, macro-F1 **72.7%**; per actor 66.7%, 75.0%, 63.3%, 86.7%. 5-class restricted (neutral = neutral + calm; fearful and disgust dropped; renormalised; 176 clips): accuracy **81.3%**, macro-F1 **80.5%**. The deployed CNN scored 46.7% on the same actors (8-class).

### Quantisation

Default dynamic int8 quantisation of the whole encoder damaged the features: the layer-average error was about fifteen times the feature scale. Per-channel weights did not help. Keeping the convolutional front-end in fp32 while quantising the transformer brought the layer-average error to 4.8%, and the accuracy loss was 1.75 points. That is inside the 2-point tolerance, so this variant ships. fp16 is effectively lossless but is 189 MB.

### Why Wav2Vec2

The frozen Wav2Vec2 average-of-layers model is about 22 points ahead of the best CNN under CV (66.8% against 44.7%), and about 26 points ahead on the held-out actors. The CNN would need a much longer training budget than was available before it could compete.

### Speed (local CPU, one clip of 3.5 s)

| Threads | Cold start (new process, first prediction) | Warm prediction (median) |
|---|---|---|
| 1 | 3.2 s | 0.97 s |
| 2 | 2.2 s | 0.62 s |

These are local laptop numbers, not Vercel numbers. The cold start includes imports, loading the 123 MB encoder, and the first run.

### Licence

Hugging Face lists `facebook/wav2vec2-base` as Apache-2.0. A third-party OpenVINO page cites an MIT licence for the same model. The model card is nearly empty. **Check the licence on the live Hugging Face page before publishing the project.**

### Limits

- The test set has 240 clips from four actors, and the classes are imbalanced. Treat the per-class numbers as indicative.
- The CV spread is wide (±6 points), so differences of a few points between candidates are not reliable.
- These are RAVDESS acted recordings. Real browser recordings are only 3 clips so far, too few to measure accuracy.

## More-data model: pooled RAVDESS + CREMA-D, five emotions (more-data branch)

This is the model the app now uses by default (`SER_LABEL_SET=5`). The previous eight-label model and the CNN remain available as fallbacks.

### Test-set protocol

- **Hold-out, fixed before training:** 14 of the 91 CREMA-D actors (1,148 clips, about 15%), chosen with a fixed seed. Their ids are in `ml/metadata/more_data/holdout.json`. No model selection used them.
- **Scored once:** a guard file (`ml/metadata/more_data/heldout_test_opened.json`) was written before scoring, and the scoring script refuses to run again. The classifier was fixed before this scoring: pooled training, five labels, C = 0.1.
- **Development data:** RAVDESS actors 01–20 plus the 77 non-held-out CREMA-D speakers (5,024 clips after dropping fearful and disgust for the five-label set). Settings were chosen with speaker-grouped five-fold CV on this data only.
- **RAVDESS actors 21–24 (secondary, labelled):** these were used in two earlier evaluations (the deployed CNN, then the first Wav2Vec2 model). This is their third use, reported only as a secondary result. It is not part of the primary test.

### Label-set comparison (speaker-grouped CV, development data, pooled training)

| Label set | Overall accuracy | Overall macro-F1 | Weakest per-class F1 |
|---|---|---|---|
| 6-class: neutral, happy, sad, angry, fearful, disgust | 68.0% | 68.0 | sad 0.58, fearful 0.63 |
| **5-class: neutral, happy, sad, angry, surprised** | **78.5%** | **78.1** | surprised 0.76, neutral 0.76 |
| 4-class: neutral, happy, sad, angry | 78.9% | 78.9 | neutral 0.76, happy 0.76 |

RAVDESS-only training (for comparison) gave 36–48% overall, and CREMA-D accuracy was only 30–43% with it. Pooling added about 30 points on CREMA-D and cost RAVDESS only 2–4 points. The full comparison, with per-corpus results and confusion matrices, is in `ml/metadata/more_data/comparison.md`.

### Why five classes

- Five classes keep surprised, which the app had before, and reach per-class F1 of 0.75–0.85.
- The four-class set scores marginally higher, but drops surprised.
- The six-class set adds fearful and disgust, which are the classes that get confused with sad and with each other, and it is weakest on sad (0.58) and fearful (0.63).

### Surprised comes from RAVDESS only

CREMA-D has no surprised clips. The surprised class therefore rests on RAVDESS: its F1 is 0.36 with RAVDESS-only training and 0.76 when pooled, which shows how fragile the class is. On the held-out CREMA-D speakers it is never predicted (zero false positives) and has no true examples, so its score there is not defined.

### Held-out results (scored once)

**Primary: 14 held-out CREMA-D speakers, 5-class (756 clips, after dropping fearful and disgust)**

- Accuracy **79.1%**, macro-F1 **78.9** (over the four classes present).
- Per class: neutral F1 0.75 (precision 0.70, recall 0.80), happy 0.79 (0.74, 0.83), sad 0.73 (0.83, 0.65), angry 0.89 (0.91, 0.88), surprised not present.
- Confusion matrix (rows = true, columns = predicted; order neutral, happy, sad, angry, surprised):

```
          neut  happ   sad  angr  surp
  neutral  135    17    15     1     0
  happy     14   163     8    11     0
  sad       43    19   128     6     0
  angry      1    20     3   172     0
  surpr      0     0     0     0     0
```

The main confusion is sad→neutral (43 clips), the reverse of the same pair in RAVDESS.

**Secondary (labelled, third use): RAVDESS actors 21–24, 5-class (176 clips)**

- Accuracy 82.9%, macro-F1 82.0 (all five classes present).
- Per class: neutral 0.90, happy 0.68, sad 0.84, angry 0.87, surprised 0.81.
- These numbers are not comparable with the 8-class results earlier in this document, because the label set is different.

### Windowing check (inference-time, not enabled)

Windowing means trimming silence and averaging over overlapping 3.5 s windows for speech longer than 3.5 s. On the 20 RAVDESS golden clips with the final classifier, it gave the same predicted class on 19 of 20. One clip changed from angry to neutral, and the largest probability change was 0.22. Because this was not stable, windowing stays off by default. It can be turned on with `SER_WINDOWING=1`.

### Previous eight-label model (fallback)

Still in the repository and reachable with `SER_LABEL_SET=8`. Its results are in the Wav2Vec2 section above.

## Evaluated, not adopted: classifier variants and HuBERT (improve branch)

These were measured on the same speaker-grouped five-fold CV over the development data (RAVDESS 01–20 and the non-held-out CREMA-D speakers, 5-class). The held-out sets were not used.

| Method | CV accuracy | CV macro-F1 | Decision |
|---|---|---|---|
| **Baseline: logistic regression on the layer average (shipped)** | 78.5 ± 1.6 | 77.8 ± 2.8 | **Kept** |
| Logistic regression on mean + std across layers | 79.3 ± 1.4 | 78.7 ± 1.6 | Not adopted: within fold noise |
| Logistic regression on top-3 layers (chosen inside the training folds) | 79.5 ± 1.8 | 78.3 ± 1.5 | Not adopted: within fold noise |
| One-hidden-layer MLP with dropout | 77.9 ± 1.6 | 76.9 ± 1.8 | Not adopted: no gain |
| Learned per-layer weights + linear | 77.8 ± 1.1 | 76.4 ± 0.6 | Not adopted: no gain |
| HuBERT-base encoder (int8, conv front-end fp32), same classifier | 80.3 ± 1.3 | 79.7 ± 1.4 | **Evaluated, not adopted** |

**Why the classifier variants were not adopted.** Every alternative lands within about 1.5 points of the baseline, which is the fold-to-fold spread. None is clearly better, so the simpler baseline stays.

**Why HuBERT was not adopted.**
- **The gain is small.** HuBERT is about 1.9 points above the shipped encoder. That's of the same order as the fold spread.
- **Both test sets are already used.** The CREMA-D hold-out was scored once for the current model, and RAVDESS actors 21–24 have been used three times. Adopting a new encoder would need a fresh unseen test set to report honestly, and none exists.
- **It isn't free to ship.** HuBERT's licence is Apache-2.0 on Hugging Face, and its int8 graph is 123 MB, with about 0.25 s per clip on CPU. That would be feasible inside the Vercel bundle limit, but the switch would need the full validation cycle again.
- **Other encoders were not evaluated.** WavLM-base-plus's licence could not be confirmed, and emotion2vec's model licence is unclear and depends on FunASR or ModelScope.

## Uncertain answers (implemented)

- **Threshold: 0.60** on the top probability, chosen from out-of-fold predictions of the shipped classifier. It is stored in `ml/config/uncertainty.json`.
- **Trade-off on CV (5-class):** at 0.60, 28% of wrong predictions are flagged and 6% of correct ones. Accuracy of the answers kept rises from 78.5% to 82.6%, and 89% of answers are kept.
- **Why 0.60:** the goal of flagging most wrong answers while keeping most correct ones was not reachable. At 0.70 only 44% of errors are flagged, with 11% of correct answers flagged.
- **Behaviour:** a flagged answer is labelled "Not sure. Try speaking clearly for 3–5 seconds", and all scores stay visible. The flag is also stored with the History entry.
- **Check:** through the local API, a golden clip with top probability 0.36 is flagged (`uncertain: true`), and one with 0.996 is not.
