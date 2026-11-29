"""Speaker-grouped CV for three label sets, RAVDESS-only versus pooled (RAVDESS + CREMA-D) training.

Label sets (calm is merged into neutral in all of them):
  6-class: neutral, happy, sad, angry, fearful, disgust        (surprised rows are excluded)
  5-class: neutral, happy, sad, angry, surprised               (fearful and disgust rows are excluded; surprised is RAVDESS only)
  4-class: neutral, happy, sad, angry                          (fearful, disgust and surprised rows are excluded)

Development data only: RAVDESS actors 01-20 and CREMA-D speakers that are NOT in the hold-out.
The hold-out speakers and RAVDESS actors 21-24 are never read here.

Folds: speakers are shuffled with a fixed seed and dealt into 5 folds, so no speaker is in train and test together.
Classifier: StandardScaler + LogisticRegression(class_weight=balanced); feature = average over the 13 layers.
C is chosen from {0.1, 1.0} by overall CV macro-F1, the same rule for both training options.

Usage: python ml/experiments/more_data/cv_more_data.py --labels 6 --out ml/metadata/more_data/cv_6class.json
"""

from __future__ import annotations

import argparse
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
PROCESSED = ROOT / "ml" / "data" / "processed"
RETRAIN_EMB = PROCESSED / "retrain" / "embeddings"
MORE = PROCESSED / "more_data"
N_FOLDS = 5
SEED = 20260503
C_GRID = (0.1, 1.0)
ORDER_8 = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
LABEL_SETS = {
    6: ("neutral", "happy", "sad", "angry", "fearful", "disgust"),
    5: ("neutral", "happy", "sad", "angry", "surprised"),
    4: ("neutral", "happy", "sad", "angry"),
}


def load_pool() -> dict[str, np.ndarray]:
    """Development clips (RAVDESS 01-20, CREMA-D not held out): corpus, speaker, emotion, 768-d layer-average feature."""
    parts = []
    ravdess = np.load(RETRAIN_EMB / "development_int8_conv_fp32_0of1.npz")
    parts.append({
        "corpus": np.array(["ravdess"] * len(ravdess["labels"])),
        "speaker": np.array([f"R{int(a):02d}" for a in ravdess["actors"]]),
        "emotion": np.array([ORDER_8[i] for i in ravdess["labels"]]),
        "feature": ravdess["layer_means"].mean(axis=1),
    })
    for path in sorted(MORE.glob("cremad_*of*.npz")):
        data = np.load(path)
        keep = data["split"] == "dev"
        parts.append({
            "corpus": np.array(["cremad"] * int(keep.sum())),
            "speaker": np.array([f"C{s}" for s in data["speaker"][keep]]),
            "emotion": data["emotion"][keep],
            "feature": data["layer_means"][keep].mean(axis=1),
        })
    return {key: np.concatenate([p[key] for p in parts]) for key in ("corpus", "speaker", "emotion", "feature")}


def fold_of_speakers(speakers: np.ndarray) -> dict[str, int]:
    rng = np.random.default_rng(SEED)
    order = list(rng.permutation(sorted(set(speakers.tolist()))))
    return {speaker: i % N_FOLDS for i, speaker in enumerate(order)}


def f1_per_class(y: np.ndarray, p: np.ndarray, k: int) -> list[float | None]:
    scores: list[float | None] = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        if tp + fp + fn == 0:
            scores.append(None)
            continue
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if pr + rc == 0 else float(2 * pr * rc / (pr + rc)))
    return scores


def summarise(y: np.ndarray, p: np.ndarray, classes: tuple[str, ...]) -> dict[str, object]:
    k = len(classes)
    per_class = f1_per_class(y, p, k)
    present = [s for s in per_class if s is not None]
    return {
        "n": int(len(y)),
        "accuracy": float(np.mean(p == y)),
        "macro_f1": float(np.mean(present)) if present else None,
        "per_class_f1": {classes[i]: (None if per_class[i] is None else round(per_class[i], 4)) for i in range(k)},
        "confusion": np.histogram2d(y, p, bins=[k, k], range=[[0, k], [0, k]])[0].astype(int).tolist(),
    }


def run(labels: int) -> dict[str, object]:
    classes = LABEL_SETS[labels]
    index = {c: i for i, c in enumerate(classes)}
    pool = load_pool()
    names = np.array([("neutral" if e == "calm" else e) for e in pool["emotion"]])
    keep = np.array([n in index for n in names])
    pool = {key: value[keep] for key, value in pool.items()}
    names = names[keep]
    y = np.array([index[n] for n in names])
    fold_map = fold_of_speakers(pool["speaker"])
    folds = np.array([fold_map[s] for s in pool["speaker"]])

    result: dict[str, object] = {"labels": labels, "classes": list(classes), "folds": N_FOLDS,
                                 "speakers": len(fold_map), "rows_total": int(len(y)), "options": {}}
    for option in ("ravdess_only", "pooled"):
        best = None
        for c in C_GRID:
            pred = np.full(len(y), -1)
            for fold in range(N_FOLDS):
                test = folds == fold
                train = ~test
                if option == "ravdess_only":
                    train = train & (pool["corpus"] == "ravdess")
                model = Pipeline([("scaler", StandardScaler()),
                                  ("clf", LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=42))])
                model.fit(pool["feature"][train], y[train])
                pred[test] = model.predict(pool["feature"][test])
            overall = summarise(y, pred, classes)
            per_corpus = {}
            for corpus in ("ravdess", "cremad"):
                m = pool["corpus"] == corpus
                per_corpus[corpus] = summarise(y[m], pred[m], classes)
            entry = {"C": c, "overall": overall, "per_corpus": per_corpus}
            if best is None or (overall["macro_f1"] or 0) > (best["overall"]["macro_f1"] or 0):
                best = entry
        result["options"][option] = best
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=int, choices=[4, 5, 6], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, entry in result["options"].items():
        o = entry["overall"]
        print(f"{args.labels}-class {name} C={entry['C']}: acc {o['accuracy']:.4f} macroF1 {o['macro_f1']:.4f} n={o['n']}")
        print("  per-class F1 (overall):", o["per_class_f1"])


if __name__ == "__main__":
    main()
