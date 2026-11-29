"""Train the final 5-class classifier on all development data and write its artifact.

Development data: RAVDESS actors 01-20 and the CREMA-D speakers NOT in the hold-out (the 'dev' split).
Labels: neutral (neutral + calm), happy, sad, angry, surprised. Fearful and disgust rows are excluded.
Classifier: StandardScaler + LogisticRegression(C=0.1, class_weight=balanced), feature = average over the 13 layers.

Writes ml/artifacts/inference/wav2vec2_classifier_5class.npz. The 8-class classifier is left unchanged.
The held-out CREMA-D speakers and RAVDESS actors 21-24 are not read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = HERE.parents[2]
RETRAIN_EMB = ROOT / "ml" / "data" / "processed" / "retrain" / "embeddings" / "development_int8_conv_fp32_0of1.npz"
MORE = ROOT / "ml" / "data" / "processed" / "more_data"
ARTIFACT = ROOT / "ml" / "artifacts" / "inference" / "wav2vec2_classifier_5class.npz"
META = ROOT / "ml" / "metadata" / "more_data" / "final_5class_training.json"
CLASSES = ("neutral", "happy", "sad", "angry", "surprised")
ORDER_8 = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
C = 0.1


def dev_data() -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    feats, names, sources = [], [], {}
    ravdess = np.load(RETRAIN_EMB)
    feats.append(ravdess["layer_means"].mean(axis=1))
    names += [ORDER_8[i] for i in ravdess["labels"]]
    sources["ravdess_actors_01_20"] = len(ravdess["labels"])
    cremad_dev = 0
    for path in sorted(MORE.glob("cremad_*of*.npz")):
        data = np.load(path)
        keep = data["split"] == "dev"
        feats.append(data["layer_means"][keep].mean(axis=1))
        names += list(data["emotion"][keep])
        cremad_dev += int(keep.sum())
    sources["cremad_dev_speakers"] = cremad_dev
    mapped = [("neutral" if n == "calm" else n) for n in names]
    keep = np.array([m in CLASSES for m in mapped])
    feature = np.concatenate(feats)[keep]
    index = {c: i for i, c in enumerate(CLASSES)}
    labels = np.array([index[m] for m, k in zip(mapped, keep) if k])
    return feature, labels, sources


def main() -> None:
    features, labels, sources = dev_data()
    model = Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=42))])
    model.fit(features, labels)
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(ARTIFACT, scaler_mean=scaler.mean_.astype(np.float64), scaler_scale=scaler.scale_.astype(np.float64),
             coef=clf.coef_.astype(np.float64), intercept=clf.intercept_.astype(np.float64), classes=np.array(CLASSES))
    counts = {CLASSES[i]: int(np.sum(labels == i)) for i in range(len(CLASSES))}
    summary = {"artifact": ARTIFACT.name, "C": C, "classes": list(CLASSES), "training_clips": int(len(labels)),
               "sources": sources, "clips_per_class": counts, "train_accuracy": float(np.mean(model.predict(features) == labels))}
    META.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
