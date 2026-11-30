"""Feasibility CV: HuBERT-base int8-conv features with the same folds and the same baseline classifier.

Uses the same speaker-grouped folds and labels as ml/data/processed/improve/dev_layers5.npz. The classifier is the
shipped baseline: StandardScaler + LogisticRegression(C=0.1, balanced) on the average over layers.
Compared against the Wav2Vec2 baseline from cv_methods.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from improve_cv import lr_fit_predict, macro_f1_and_per_class  # noqa: E402

PROCESSED = ROOT / "ml" / "data" / "processed" / "improve"
OUT = ROOT / "ml" / "metadata" / "improve" / "hubert_feasibility_cv.json"


def main() -> None:
    dev = np.load(PROCESSED / "dev_layers5.npz")
    y, folds, corpus = dev["y"], dev["fold"], dev["corpus"]
    X = np.zeros((len(y), 13, 768), dtype=np.float32)
    filled = np.zeros(len(y), dtype=bool)
    for shard in (0, 1):
        d = np.load(PROCESSED / f"hubert_dev5_{shard}of2.npz")
        X[d["index"]] = d["X"]
        filled[d["index"]] = True
    assert filled.all(), "HuBERT features are missing for some clips"
    avg = X.mean(axis=1)
    oof = np.zeros((len(y), 5))
    per_fold = []
    for fold in range(5):
        test = folds == fold
        oof[test] = lr_fit_predict(avg[~test], y[~test], avg[test])
        per_fold.append(float(np.mean(oof[test].argmax(axis=1) == y[test])))
    pred = oof.argmax(axis=1)
    per_fold_f1 = [macro_f1_and_per_class(y[folds == f], pred[folds == f])[0] for f in range(5)]
    f1, per_class = macro_f1_and_per_class(y, pred)
    summary = {
        "model": "facebook/hubert-base-ls960 (int8, conv front-end fp32)",
        "classifier": "StandardScaler + LogisticRegression(C=0.1, balanced) on the layer average",
        "accuracy_mean": round(float(np.mean(per_fold)), 4), "accuracy_std": round(float(np.std(per_fold, ddof=1)), 4),
        "macro_f1_mean": round(float(np.mean(per_fold_f1)), 4), "macro_f1_std": round(float(np.std(per_fold_f1, ddof=1)), 4),
        "pooled_macro_f1": round(f1, 4), "per_class_f1_order": ["neutral", "happy", "sad", "angry", "surprised"], "per_class_f1": per_class,
        "per_corpus_accuracy": {c: round(float(np.mean(pred[corpus == c] == y[corpus == c])), 4) for c in ("ravdess", "cremad")},
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
