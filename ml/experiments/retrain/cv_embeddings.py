"""Five-fold actor-grouped CV of the chosen classifier on a given embedding file (actors 01-20 only).

Classifier: StandardScaler + LogisticRegression(C=1, class_weight=balanced), the same as the fp32 result.
Feature: average over the 13 layers of the time-mean (the chosen pooling).

Usage:
    python ml/experiments/retrain/cv_embeddings.py --embeddings <file.npz> --name <label>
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

from common import CLASS_ORDER, METADATA, N_FOLDS, confusion, fold_split, macro_f1  # noqa: E402

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def load_features(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path)
    features = data["layer_means"].mean(axis=1)
    return features, data["labels"], data["actors"]


def run_cv(features: np.ndarray, labels: np.ndarray, actors: np.ndarray) -> dict[str, object]:
    folds = []
    all_idx, all_probs, all_labels = [], [], []
    for fold in range(N_FOLDS):
        split = fold_split(fold)
        train = np.flatnonzero(np.isin(actors, split["train"]))
        test = np.flatnonzero(np.isin(actors, split["test"]))
        model = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42))])
        model.fit(features[train], labels[train])
        probs = model.predict_proba(features[test])
        pred = probs.argmax(axis=1)
        folds.append({"fold": fold, "accuracy": float(np.mean(pred == labels[test])), "macro_f1": macro_f1(labels[test], pred)})
        all_idx.append(test)
        all_probs.append(probs)
        all_labels.append(labels[test])
    accuracies = np.array([f["accuracy"] for f in folds])
    f1s = np.array([f["macro_f1"] for f in folds])
    probs = np.concatenate(all_probs)
    y = np.concatenate(all_labels)
    pred = probs.argmax(axis=1)
    return {
        "folds": folds,
        "accuracy_mean": float(accuracies.mean()),
        "accuracy_std": float(accuracies.std(ddof=1)),
        "macro_f1_mean": float(f1s.mean()),
        "macro_f1_std": float(f1s.std(ddof=1)),
        "pooled_accuracy": float(np.mean(pred == y)),
        "pooled_macro_f1": macro_f1(y, pred),
        "pooled_confusion_matrix": confusion(y, pred).tolist(),
        "class_order": list(CLASS_ORDER),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    features, labels, actors = load_features(args.embeddings)
    result = run_cv(features, labels, actors)
    result["embeddings_file"] = args.embeddings.name
    result["name"] = args.name
    out = METADATA / f"cv_embeddings_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{args.name}: accuracy {result['accuracy_mean']:.4f} ± {result['accuracy_std']:.4f}, "
          f"macro-F1 {result['macro_f1_mean']:.4f} ± {result['macro_f1_std']:.4f}")


if __name__ == "__main__":
    main()
