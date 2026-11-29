"""Shared definitions for the retraining experiments.

Only RAVDESS actors 01-20 are used here. Actors 21-24 are the held-out test
set and are never loaded by any code in this package until the final model is
approved (see the phase 5 notes in docs/model-results.md).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "ml" / "metadata" / "ravdess_manifest.csv"
PROCESSED = ROOT / "ml" / "data" / "processed" / "retrain"
METADATA = ROOT / "ml" / "metadata" / "retrain"
RECORDINGS = ROOT / "recordings"

CLASS_ORDER = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
DEVELOPMENT_ACTORS = tuple(range(1, 21))  # 01-20 only
TEST_ACTORS = frozenset(range(21, 25))  # never loaded by the experiments
N_FOLDS = 5
AUGMENTATION_COPIES = 3
FEATURE_SHAPE = (64, 219)


def load_development_manifest() -> list[dict[str, str]]:
    """Return manifest rows for actors 01-20, sorted by path. Asserts no test actor is present."""
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)]
    selected = []
    for row in rows:
        actor = int(row["actor_id"])
        if actor in TEST_ACTORS:
            continue
        if actor in DEVELOPMENT_ACTORS:
            selected.append(row)
    assert len(selected) == 20 * 60, f"expected 1200 development clips, found {len(selected)}"
    assert not any(int(r["actor_id"]) in TEST_ACTORS for r in selected)
    return sorted(selected, key=lambda r: r["relative_path"])


def fold_of_actor(actor: int) -> int:
    """Fold index 0-4. Folds mix genders: odd actors are male, even actors are female."""
    return (actor - 1) % N_FOLDS


def fold_split(test_fold: int) -> dict[str, tuple[int, ...]]:
    """Actors for one outer fold: test (4 actors), inner validation (4), train (12)."""
    val_fold = (test_fold + 1) % N_FOLDS
    actors = {"test": [], "validation": [], "train": []}
    for actor in DEVELOPMENT_ACTORS:
        fold = fold_of_actor(actor)
        if fold == test_fold:
            actors["test"].append(actor)
        elif fold == val_fold:
            actors["validation"].append(actor)
        else:
            actors["train"].append(actor)
    return {name: tuple(values) for name, values in actors.items()}


def label_index(emotion: str) -> int:
    return CLASS_ORDER.index(emotion)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: int = len(CLASS_ORDER)) -> float:
    scores = []
    for label in range(classes):
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def confusion(y_true: np.ndarray, y_pred: np.ndarray, classes: int = len(CLASS_ORDER)) -> np.ndarray:
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix
