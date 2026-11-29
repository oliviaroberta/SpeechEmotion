"""Phase 5: train the final classifier on actors 01-20 and evaluate ONCE on actors 21-24.

Steps (run in this order, once):
  --stage train : fit StandardScaler + LogisticRegression(C=1, balanced) on all development clips,
                  using features from the SHIPPED encoder graph (int8 conv front-end), and write
                  ml/artifacts/inference/wav2vec2_classifier.npz.
  --stage test  : score the held-out test actors 21-24 with the shipped encoder. Refuses to run if
                  the guard file exists, so the test set is opened exactly once for the final model.

Nothing is tuned here. Hyper-parameters are the ones fixed before the CV comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from common import CLASS_ORDER, METADATA, PROCESSED, ROOT, confusion, macro_f1  # noqa: E402

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

DEV = PROCESSED / "embeddings" / "development_int8_conv_fp32_0of1.npz"
TEST = PROCESSED / "embeddings" / "test_int8_conv_fp32_0of1.npz"
ARTIFACT = ROOT / "ml" / "artifacts" / "inference" / "wav2vec2_classifier.npz"
GUARD = METADATA / "final_test_opened.json"
RESTRICTED = ("neutral", "happy", "sad", "angry", "surprised")


def restricted_5class(probs: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    index = {label: i for i, label in enumerate(CLASS_ORDER)}
    keep = np.array([CLASS_ORDER[y] not in ("fearful", "disgust") for y in labels])
    p = probs[keep]
    merged = np.stack([p[:, index["neutral"]] + p[:, index["calm"]], p[:, index["happy"]], p[:, index["sad"]], p[:, index["angry"]], p[:, index["surprised"]]], axis=1)
    merged = merged / merged.sum(axis=1, keepdims=True)
    mapped = np.array([RESTRICTED.index("neutral" if CLASS_ORDER[y] in ("neutral", "calm") else CLASS_ORDER[y]) for y in labels[keep]])
    preds = merged.argmax(axis=1)
    return {
        "accuracy": float(np.mean(preds == mapped)),
        "macro_f1": macro_f1(mapped, preds, classes=5),
        "count": int(keep.sum()),
        "confusion": confusion(mapped, preds, classes=5).tolist(),
        "classes": list(RESTRICTED),
    }


def train() -> None:
    data = np.load(DEV)
    features = data["layer_means"].mean(axis=1).astype(np.float64)
    labels = data["labels"]
    model = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=42))])
    model.fit(features, labels)
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["classifier"]
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        ARTIFACT,
        scaler_mean=scaler.mean_.astype(np.float64),
        scaler_scale=scaler.scale_.astype(np.float64),
        coef=clf.coef_.astype(np.float64),
        intercept=clf.intercept_.astype(np.float64),
        classes=np.array(CLASS_ORDER),
    )
    train_pred = model.predict(features)
    print(json.dumps({"artifact": ARTIFACT.name, "train_clips": int(len(labels)), "train_accuracy": float(np.mean(train_pred == labels)), "coef_shape": list(clf.coef_.shape)}, indent=2))


def test() -> None:
    if GUARD.exists():
        raise SystemExit(f"The test actors were already scored once ({GUARD.name}). Do not run this again.")
    data = np.load(TEST)
    features = data["layer_means"].mean(axis=1).astype(np.float64)
    labels = data["labels"]
    actors = data["actors"]
    arrays = np.load(ARTIFACT)
    probs = np.zeros((len(labels), 8))
    z = (features - arrays["scaler_mean"]) / arrays["scaler_scale"]
    logits = z @ arrays["coef"].T + arrays["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)
    result = {
        "evaluation": "final model, test actors 21-24, evaluated ONCE",
        "clips": int(len(labels)),
        "accuracy_8class": float(np.mean(preds == labels)),
        "macro_f1_8class": macro_f1(labels, preds),
        "confusion_8class": confusion(labels, preds).tolist(),
        "per_actor_accuracy": {str(a): float(np.mean(preds[actors == a] == labels[actors == a])) for a in sorted(set(actors.tolist()))},
        "restricted_5class": restricted_5class(probs, labels),
        "class_order": list(CLASS_ORDER),
    }
    METADATA.mkdir(parents=True, exist_ok=True)
    (METADATA / "final_test_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    GUARD.write_text(json.dumps({"opened_for": "final wav2vec2 classifier", "clips": int(len(labels))}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("clips", "accuracy_8class", "macro_f1_8class", "restricted_5class")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "test"], required=True)
    args = parser.parse_args()
    train() if args.stage == "train" else test()


if __name__ == "__main__":
    main()
