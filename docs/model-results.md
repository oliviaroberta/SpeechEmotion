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
| Same, int8 default dynamic quantisation | see note | see note | 95 MB | Feature error ~15× the feature scale; not usable |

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
