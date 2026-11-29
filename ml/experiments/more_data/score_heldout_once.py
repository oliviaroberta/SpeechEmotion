"""Score the held-out test set ONCE with the final 5-class classifier.

Primary test: the 14 held-out CREMA-D speakers (metadata/more_data/holdout.json), 5-class.
Secondary (clearly labelled): RAVDESS actors 21-24, their third use, 5-class.

Protocol: the guard file is written BEFORE anything is scored. The script refuses to run if the guard exists.
Features come from the stored shipped-encoder embeddings (single 3.5 s window, the default inference path).
Classifier: ml/artifacts/inference/wav2vec2_classifier_5class.npz, numpy only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

ROOT = HERE.parents[2]
MORE = ROOT / "ml" / "data" / "processed" / "more_data"
RETRAIN_TEST = ROOT / "ml" / "data" / "processed" / "retrain" / "embeddings" / "test_int8_conv_fp32_0of1.npz"
ARTIFACT = ROOT / "ml" / "artifacts" / "inference" / "wav2vec2_classifier_5class.npz"
META = ROOT / "ml" / "metadata" / "more_data"
GUARD = META / "heldout_test_opened.json"
RESULT = META / "heldout_result.json"
CLASSES = ("neutral", "happy", "sad", "angry", "surprised")
ORDER_8 = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")


def classifier(features: np.ndarray) -> np.ndarray:
    a = np.load(ARTIFACT)
    z = (features - a["scaler_mean"]) / a["scaler_scale"]
    logits = z @ a["coef"].T + a["intercept"]
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, object]:
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y, p), 1)
    per_class = {}
    f1s = []
    for c in range(k):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        if cm[c, :].sum() == 0:
            per_class[CLASSES[c]] = {"f1": None, "note": "no true examples in this test set", "predicted_count": int(cm[:, c].sum())}
            continue
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        f1s.append(f1)
        per_class[CLASSES[c]] = {"f1": round(float(f1), 4), "precision": round(float(pr), 4), "recall": round(float(rc), 4), "true_count": int(cm[c, :].sum())}
    return {
        "n": int(len(y)),
        "accuracy": round(float(np.mean(y == p)), 4),
        "macro_f1_over_classes_with_true_examples": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion_rows_true_columns_predicted": cm.tolist(),
        "order": list(CLASSES),
    }


def main() -> None:
    if GUARD.exists():
        raise SystemExit(f"The held-out test set was already scored ({GUARD.name}). Do not run this again.")
    GUARD.write_text(json.dumps({"opened_for": "final 5-class wav2vec2 classifier", "status": "scoring started",
                                 "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n", encoding="utf-8")

    holdout = json.loads((META / "holdout.json").read_text(encoding="utf-8"))["cremad_speakers"]
    feats, labels, speakers = [], [], []
    for path in sorted(MORE.glob("cremad_*of*.npz")):
        d = np.load(path)
        keep = np.isin(d["speaker"], holdout)
        names = np.array([("neutral" if e == "calm" else e) for e in d["emotion"][keep]])
        ok = np.isin(names, CLASSES)  # drops fearful and disgust
        feats.append(d["layer_means"][keep][ok].mean(axis=1))
        labels += [CLASSES.index(n) for n in names[ok]]
        speakers += list(d["speaker"][keep][ok])
    crema_x = np.concatenate(feats)
    crema_y = np.array(labels)
    crema_p = classifier(crema_x).argmax(axis=1)

    ravdess = np.load(RETRAIN_TEST)
    names = np.array([("neutral" if ORDER_8[i] == "calm" else ORDER_8[i]) for i in ravdess["labels"]])
    ok = np.isin(names, CLASSES)
    rav_x = ravdess["layer_means"][ok].mean(axis=1)
    rav_y = np.array([CLASSES.index(n) for n in names[ok]])
    rav_p = classifier(rav_x).argmax(axis=1)

    result = {
        "protocol": "held-out test scored once; guard written before scoring",
        "classifier": ARTIFACT.name,
        "primary_cremad_holdout_speakers": {
            "speakers": sorted(set(holdout)),
            "speakers_count": len(set(holdout)),
            **metrics(crema_y, crema_p),
        },
        "secondary_ravdess_actors_21_24_third_use": {
            "label": "SECONDARY, third use of these actors; not part of the primary test",
            **metrics(rav_y, rav_p),
        },
        "note": "surprised has no true examples in CREMA-D, so its F1 is undefined there; its predictions still count as false positives.",
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    GUARD.write_text(json.dumps({"opened_for": "final 5-class wav2vec2 classifier", "status": "scored once",
                                 "clips": int(len(crema_y)), "result": RESULT.name}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"primary": {k: result["primary_cremad_holdout_speakers"][k] for k in ("n", "accuracy", "macro_f1_over_classes_with_true_examples")},
                      "secondary": {k: result["secondary_ravdess_actors_21_24_third_use"][k] for k in ("n", "accuracy", "macro_f1_over_classes_with_true_examples")}}, indent=2))


if __name__ == "__main__":
    main()
