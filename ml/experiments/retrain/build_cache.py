"""Build the cached Log-Mel features for the retraining experiments (actors 01-20 only).

Each clip goes through the deployed preprocessing (light_features: soxr resample,
silence trim, 3.5 s fit) and the deployed Log-Mel. Augmented copies are made
from the preprocessed waveform and turned into Log-Mel with the same function.
Augmentation is seeded per clip, so the cache is reproducible.

Output (git-ignored): ml/data/processed/retrain/features.npz
Run from the project root:
    .venv\\Scripts\\python.exe ml\\experiments\\retrain\\build_cache.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))  # project root, so `ml.src` imports work

from augment import augment  # noqa: E402
from common import AUGMENTATION_COPIES, CLASS_ORDER, PROCESSED, ROOT, label_index, load_development_manifest  # noqa: E402

from ml.src import light_features  # noqa: E402

SEED = 20260401


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rows = load_development_manifest()
    n = len(rows)
    logmel = np.zeros((n, 64, 219), dtype=np.float32)
    aug_logmel = np.zeros((n, AUGMENTATION_COPIES, 64, 219), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    actors = np.zeros(n, dtype=np.int64)
    operations: list[list[list[str]]] = []
    started = time.time()
    for index, row in enumerate(rows):
        samples, rate = light_features.read_wav(ROOT / row["relative_path"])
        waveform = light_features.preprocess_waveform(samples, rate)
        logmel[index] = light_features.log_mel_spectrogram(waveform)
        labels[index] = label_index(row["emotion"])
        actors[index] = int(row["actor_id"])
        clip_ops = []
        for copy in range(AUGMENTATION_COPIES):
            rng = np.random.default_rng([SEED, index, copy])
            augmented, applied = augment(waveform, rng)
            aug_logmel[index, copy] = light_features.log_mel_spectrogram(augmented)
            clip_ops.append(applied)
        operations.append(clip_ops)
        if index % 200 == 0:
            print(f"{index:4d}/{n} clips, {time.time() - started:6.1f}s", flush=True)

    np.savez(PROCESSED / "features.npz", logmel=logmel, aug_logmel=aug_logmel, labels=labels, actors=actors)
    paths = [row["relative_path"].replace("\\", "/") for row in rows]
    summary = {
        "clips": n,
        "actors": sorted({int(a) for a in actors}),
        "augmentation_copies_per_clip": AUGMENTATION_COPIES,
        "seed": SEED,
        "class_order": list(CLASS_ORDER),
        "label_counts": {CLASS_ORDER[i]: int(np.sum(labels == i)) for i in range(len(CLASS_ORDER))},
        "paths": paths,
        "augmentations_applied_first_clip": operations[0],
        "build_seconds": round(time.time() - started, 1),
    }
    (PROCESSED / "features_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {n} clips with {AUGMENTATION_COPIES} augmented copies each in {summary['build_seconds']} s")


if __name__ == "__main__":
    main()
