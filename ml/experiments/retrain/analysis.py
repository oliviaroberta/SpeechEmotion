"""Build the comparison tables from the saved cross-validation predictions.

Reads ml/metadata/retrain/cv_*.json and cv_predictions/*.npz and writes
ml/metadata/retrain/comparison.md (and comparison.json). Nothing here is
trained or tuned; it only summarises results already produced.

Restricted 5-class result: neutral = neutral + calm; recordings whose true label
is fearful or disgust are dropped; the probabilities are renormalised over
neutral, happy, sad, angry and surprised.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from common import CLASS_ORDER, METADATA, confusion, macro_f1  # noqa: E402

RESTRICTED = ("neutral", "happy", "sad", "angry", "surprised")


def restricted(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    index = {label: i for i, label in enumerate(CLASS_ORDER)}
    keep = np.array([CLASS_ORDER[label] not in ("fearful", "disgust") for label in labels])
    probs = probabilities[keep]
    merged = np.stack(
        [probs[:, index["neutral"]] + probs[:, index["calm"]], probs[:, index["happy"]], probs[:, index["sad"]], probs[:, index["angry"]], probs[:, index["surprised"]]],
        axis=1,
    )
    merged = merged / np.maximum(merged.sum(axis=1, keepdims=True), 1e-12)
    mapped = np.array([RESTRICTED.index("neutral" if CLASS_ORDER[label] in ("neutral", "calm") else CLASS_ORDER[label]) for label in labels[keep]])
    preds = merged.argmax(axis=1)
    return {
        "accuracy": float(np.mean(preds == mapped)),
        "macro_f1": macro_f1(mapped, preds, classes=5),
        "count": int(keep.sum()),
        "confusion": confusion(mapped, preds, classes=5).tolist(),
    }


def pooled_metrics(name: str, prediction_file: Path) -> dict[str, object]:
    data = np.load(prediction_file)
    probs, labels = data["probabilities"], data["labels"]
    preds = probs.argmax(axis=1)
    return {
        "name": name,
        "accuracy_pooled": float(np.mean(preds == labels)),
        "macro_f1_pooled": macro_f1(labels, preds),
        "confusion_8class": confusion(labels, preds).tolist(),
        "restricted_5class_pooled": restricted(probs, labels),
    }


def fold_stats(summary: dict) -> tuple[float, float, float, float]:
    accuracies = np.array([f["accuracy"] for f in summary["folds"]])
    f1s = np.array([f["macro_f1"] for f in summary["folds"]])
    return float(accuracies.mean()), float(accuracies.std(ddof=1)), float(f1s.mean()), float(f1s.std(ddof=1))


def format_cm(matrix: list[list[int]], names: tuple[str, ...]) -> str:
    width = max(len(n) for n in names) + 1
    header = " " * width + " ".join(f"{n[:6]:>6s}" for n in names)
    rows = [f"{names[i]:>{width}s}" + " ".join(f"{v:6d}" for v in row) for i, row in enumerate(matrix)]
    return "\n".join([header] + rows)


def main() -> None:
    rows = []
    cnn_configs = {}
    for config in ("C0", "C1", "C2", "C3"):
        summary_file = METADATA / f"cv_{config}.json"
        pred_file = METADATA / "cv_predictions" / f"{config}.npz"
        if not summary_file.exists():
            continue
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        cnn_configs[config] = summary
        acc, acc_sd, f1, f1_sd = fold_stats(summary)
        pooled = pooled_metrics(config, pred_file)
        rows.append({"model": f"CNN {config}: {summary['description']}", "accuracy_mean": acc, "accuracy_std": acc_sd, "macro_f1_mean": f1, "macro_f1_std": f1_sd, **pooled})

    for variant in ("last_layer_mean_std", "layer_average_mean", "layer6_mean"):
        pred_file = METADATA / "cv_predictions" / f"wav2vec2_{variant}.npz"
        wav_summary = METADATA / "cv_wav2vec2.json"
        if not pred_file.exists() or not wav_summary.exists():
            continue
        summary = json.loads(wav_summary.read_text(encoding="utf-8"))["variants"][variant]
        pooled = pooled_metrics(variant, pred_file)
        rows.append({"model": f"Wav2Vec2-base frozen + logistic regression ({variant})", "accuracy_mean": summary["accuracy_mean"], "accuracy_std": summary["accuracy_std"], "macro_f1_mean": summary["macro_f1_mean"], "macro_f1_std": summary["macro_f1_std"], **pooled})

    lines = ["# Cross-validation comparison (RAVDESS actors 01-20, 5 actor-grouped folds)", "",
             "| Model | CV accuracy (mean ± sd) | CV macro-F1 (mean ± sd) | Pooled accuracy | Pooled macro-F1 | 5-class accuracy | 5-class macro-F1 |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        r5 = row["restricted_5class_pooled"]
        lines.append(f"| {row['model']} | {row['accuracy_mean']:.3f} ± {row['accuracy_std']:.3f} | {row['macro_f1_mean']:.3f} ± {row['macro_f1_std']:.3f} | "
                     f"{row['accuracy_pooled']:.3f} | {row['macro_f1_pooled']:.3f} | {r5['accuracy']:.3f} | {r5['macro_f1']:.3f} |")
    lines += ["", "Pooled = every clip scored once across the five folds. 5-class: neutral = neutral + calm; fearful and disgust dropped; renormalised.", ""]
    for row in rows:
        lines += [f"## Confusion matrix (pooled, 8 classes): {row['model']}", "", "```", format_cm(row["confusion_8class"], CLASS_ORDER), "```", ""]
        lines += ["5-class confusion (order neutral, happy, sad, angry, surprised):", "", "```", format_cm(row["restricted_5class_pooled"]["confusion"], RESTRICTED), "```", ""]

    (METADATA / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (METADATA / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
