"""Actor-grouped 5-fold cross-validation for CNN configurations (actors 01-20 only).

For each configuration and each outer fold:
  * test actors (4)      : scored once, never used for training or early stopping
  * validation actors (4): early stopping and learning-rate reduction
  * training actors (12) : fit the model (originals, plus augmented copies when enabled)

Normalisation statistics (global mode) come from the training actors only.
Per-utterance mode uses each clip's own statistics and needs no fitting.

Run from the project root (background run recommended, about 1 hour):
    .venv\\Scripts\\python.exe ml\\experiments\\retrain\\cnn_cv.py --configs C0 C1 C2 C3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import os  # noqa: E402

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402

MAX_EPOCHS = 60
MAX_EPOCHS_OVERRIDE: int | None = None
PATIENCE = 15
LR_PATIENCE = 5

from common import CLASS_ORDER, METADATA, N_FOLDS, PROCESSED, confusion, fold_split, macro_f1  # noqa: E402

PER_UTTERANCE_STD_FLOOR_DB = 1.0
EPS = 1e-6


@dataclass(frozen=True)
class Config:
    name: str
    description: str
    waveform_augmentation: bool
    dropout: bool
    normalisation: str  # "global" or "per_utterance"
    spec_augment: bool


CONFIGS = {
    "C0": Config("C0", "Current recipe: global normalisation, no dropout, no augmentation", False, False, "global", False),
    "C1": Config("C1", "Waveform augmentation + SpecAugment + dropout, global normalisation", True, True, "global", True),
    "C2": Config("C2", "Waveform augmentation + SpecAugment + dropout, per-utterance normalisation", True, True, "per_utterance", True),
    "C3": Config("C3", "SpecAugment + dropout, per-utterance normalisation, no waveform augmentation", False, True, "per_utterance", True),
}


def build_model(dropout: bool) -> tf.keras.Model:
    """Same layer layout as the deployed CNN, with optional dropout (rates from cnn_regularized_augmented.json)."""
    rates = [0.05, 0.1, 0.15] if dropout else [0.0, 0.0, 0.0]
    dense_rate = 0.2 if dropout else 0.0
    inputs = tf.keras.Input(shape=(64, 219, 1), name="log_mel")
    x = inputs
    for filters, rate in zip((32, 64, 128), rates):
        x = tf.keras.layers.Conv2D(filters, 3, use_bias=True)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        if rate:
            x = tf.keras.layers.Dropout(rate)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    if dense_rate:
        x = tf.keras.layers.Dropout(dense_rate)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_ORDER), activation="softmax", name="emotion")(x)
    return tf.keras.Model(inputs, outputs)


def normalise(logmel: np.ndarray, mode: str, band_mean: np.ndarray | None, band_std: np.ndarray | None) -> np.ndarray:
    """logmel: (n, 64, 219). Returns (n, 64, 219, 1) float32."""
    if mode == "global":
        normalised = (logmel - band_mean[None, :, None]) / band_std[None, :, None]
    else:
        mean = logmel.mean(axis=2, keepdims=True)
        std = np.maximum(logmel.std(axis=2, keepdims=True), PER_UTTERANCE_STD_FLOOR_DB)
        normalised = (logmel - mean) / std
    return normalised.astype(np.float32)[..., None]


def spec_augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One or two frequency masks (up to 8 bands) and time masks (up to 25 frames), set to 0 (the mean after normalisation)."""
    out = x.copy()
    for _ in range(int(rng.integers(1, 3))):
        width = int(rng.integers(0, 9))
        start = int(rng.integers(0, 64 - width + 1))
        out[start : start + width] = 0.0
    for _ in range(int(rng.integers(1, 3))):
        width = int(rng.integers(0, 26))
        start = int(rng.integers(0, 219 - width + 1))
        out[:, start : start + width] = 0.0
    return out


def class_weights(labels: np.ndarray) -> dict[int, float]:
    counts = np.bincount(labels, minlength=len(CLASS_ORDER)).astype(float)
    total = len(labels)
    return {c: total / (len(CLASS_ORDER) * counts[c]) for c in range(len(CLASS_ORDER)) if counts[c] > 0}


def run_fold(config: Config, fold: int, data: dict[str, np.ndarray], seed: int, learning_rate: float = 1e-3) -> dict[str, object]:
    split = fold_split(fold)
    actors = data["actors"]
    labels = data["labels"]
    idx_train = np.flatnonzero(np.isin(actors, split["train"]))
    idx_val = np.flatnonzero(np.isin(actors, split["validation"]))
    idx_test = np.flatnonzero(np.isin(actors, split["test"]))

    if config.normalisation == "global":
        band_mean = data["logmel"][idx_train].mean(axis=(0, 2))
        band_std = data["logmel"][idx_train].std(axis=(0, 2)) + EPS
    else:
        band_mean = band_std = None

    val_x = normalise(data["logmel"][idx_val], config.normalisation, band_mean, band_std)
    val_y = labels[idx_val]
    test_x = normalise(data["logmel"][idx_test], config.normalisation, band_mean, band_std)
    test_y = labels[idx_test]

    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(config.dropout)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy")

    weights = class_weights(labels[idx_train])
    best = {"macro_f1": -1.0, "epoch": -1, "weights": None}
    stale = 0
    lr_stale = 0
    max_epochs, patience, lr_patience = (MAX_EPOCHS if MAX_EPOCHS_OVERRIDE is None else MAX_EPOCHS_OVERRIDE), PATIENCE, LR_PATIENCE
    history = []
    started = time.time()
    for epoch in range(max_epochs):
        # Build this epoch's training set: originals, plus one random augmented variant per clip if enabled.
        chosen = []
        for i in idx_train:
            options = [data["logmel"][i]]
            if config.waveform_augmentation:
                options += list(data["aug_logmel"][i])
            chosen.append(options[int(rng.integers(0, len(options)))])
        epoch_logmel = np.stack(chosen)
        epoch_x = normalise(epoch_logmel, config.normalisation, band_mean, band_std)
        if config.spec_augment:
            epoch_x = np.stack([spec_augment(x[..., 0], rng)[..., None] for x in epoch_x])
        epoch_y = labels[idx_train]
        order = rng.permutation(len(epoch_y))
        model.fit(epoch_x[order], epoch_y[order], epochs=1, batch_size=32, class_weight=weights, verbose=0)

        val_pred = model.predict(val_x, batch_size=64, verbose=0).argmax(axis=1)
        val_f1 = macro_f1(val_y, val_pred)
        val_acc = float(np.mean(val_pred == val_y))
        history.append({"epoch": epoch, "val_macro_f1": round(val_f1, 4), "val_accuracy": round(val_acc, 4)})
        print(f"    epoch {epoch:2d} val macro-F1 {val_f1:.4f} val acc {val_acc:.4f} lr {float(model.optimizer.learning_rate.numpy()):.5f} ({time.time() - started:.0f} s)", flush=True)
        if val_f1 > best["macro_f1"] + 1e-6:
            best = {"macro_f1": val_f1, "epoch": epoch, "weights": model.get_weights()}
            stale = 0
            lr_stale = 0
        else:
            stale += 1
            lr_stale += 1
            if lr_stale >= lr_patience:
                lr = float(model.optimizer.learning_rate.numpy())
                model.optimizer.learning_rate.assign(max(lr * 0.5, 1e-5))
                lr_stale = 0
        if stale >= patience:
            break

    model.set_weights(best["weights"])
    probs = model.predict(test_x, batch_size=64, verbose=0)
    pred = probs.argmax(axis=1)
    result = {
        "fold": fold,
        "test_actors": list(split["test"]),
        "validation_actors": list(split["validation"]),
        "train_actors": list(split["train"]),
        "epochs_run": len(history),
        "best_epoch": int(best["epoch"]),
        "accuracy": float(np.mean(pred == test_y)),
        "balanced_accuracy": float(np.mean([np.mean(pred[test_y == c] == c) for c in np.unique(test_y)])),
        "macro_f1": macro_f1(test_y, pred),
        "seconds": round(time.time() - started, 1),
        "history": history,
    }
    return {"result": result, "indices": idx_test, "probabilities": probs, "labels": test_y}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    parser.add_argument("--threads", type=int, default=8, help="TensorFlow intra-op threads")
    parser.add_argument("--tag", default="", help="suffix for output files, e.g. _p1")
    parser.add_argument("--lr", type=float, default=1e-3, help="initial Adam learning rate")
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()
    global MAX_EPOCHS_OVERRIDE
    MAX_EPOCHS_OVERRIDE = args.max_epochs
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    cache = np.load(PROCESSED / "features.npz")
    data = {"logmel": cache["logmel"], "aug_logmel": cache["aug_logmel"], "labels": cache["labels"], "actors": cache["actors"]}
    METADATA.mkdir(parents=True, exist_ok=True)
    (METADATA / "cv_predictions").mkdir(exist_ok=True)

    for name in args.configs:
        config = CONFIGS[name]
        folds = []
        all_indices, all_probs, all_labels = [], [], []
        for fold in args.folds:
            output = run_fold(config, fold, data, seed=100 + fold, learning_rate=args.lr)
            folds.append(output["result"])
            print(f"{name} fold {fold}: acc {output['result']['accuracy']:.4f} macro-F1 {output['result']['macro_f1']:.4f} "
                  f"best epoch {output['result']['best_epoch']} ({output['result']['seconds']} s)", flush=True)
            all_indices.append(output["indices"])
            all_probs.append(output["probabilities"])
            all_labels.append(output["labels"])
        indices = np.concatenate(all_indices)
        probs = np.concatenate(all_probs)
        labels = np.concatenate(all_labels)
        pred = probs.argmax(axis=1)
        np.savez(METADATA / "cv_predictions" / f"{name}{args.tag}.npz", indices=indices, probabilities=probs, labels=labels)
        accuracies = np.array([f["accuracy"] for f in folds])
        macro_f1s = np.array([f["macro_f1"] for f in folds])
        summary = {
            "config": name,
            "description": config.description,
            "folds": folds,
            "accuracy_mean": float(accuracies.mean()),
            "accuracy_std": float(accuracies.std(ddof=1)) if len(accuracies) > 1 else 0.0,
            "macro_f1_mean": float(macro_f1s.mean()),
            "macro_f1_std": float(macro_f1s.std(ddof=1)) if len(macro_f1s) > 1 else 0.0,
            "pooled_accuracy": float(np.mean(pred == labels)),
            "pooled_macro_f1": macro_f1(labels, pred),
            "pooled_confusion_matrix": confusion(labels, pred).tolist(),
            "class_order": list(CLASS_ORDER),
        }
        (METADATA / f"cv_{name}{args.tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"== {name}: accuracy {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}, "
              f"macro-F1 {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
