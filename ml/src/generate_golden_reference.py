"""Generate the golden reference for the frozen CNN inference path.

Runs the CURRENT TensorFlow/librosa inference pipeline on a fixed, seeded
selection of RAVDESS clips from training/validation actors only (01-20) and
stores, per clip, the intermediate arrays and the final prediction. Later
inference implementations must match this reference.

Run from the project root:
    .venv\\Scripts\\python.exe ml\\src\\generate_golden_reference.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audio_features import extract_log_mel_spectrogram, load_feature_config  # noqa: E402
from audio_preprocessing import load_preprocessing_config, preprocess_audio_file  # noqa: E402
from predict_audio import (  # noqa: E402
    INFERENCE_ARTIFACT_DIR,
    MODEL_IDENTIFIER,
    load_prediction_resources,
    predict_audio_file,
    prepare_audio_file,
)

MANIFEST = ROOT / "ml" / "metadata" / "ravdess_manifest.csv"
OUT_DIR = ROOT / "ml" / "tests" / "golden"
SEED = 42
ALLOWED_SPLITS = {"train", "validation"}  # Never the test actors (21-24).
CLIPS_PER_EMOTION = 2
EXTRA_CLIPS = 4  # Extra clips so the set has ~20 items and covers stereo/long/short cases.


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_clips() -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] in ALLOWED_SPLITS]
    assert all(int(row["actor_id"]) <= 20 for row in rows), "test actors leaked into golden selection"
    rng = random.Random(SEED)
    chosen: list[dict[str, str]] = []
    for emotion in sorted({row["emotion"] for row in rows}):
        pool = sorted((row for row in rows if row["emotion"] == emotion), key=lambda r: r["relative_path"])
        chosen.extend(rng.sample(pool, CLIPS_PER_EMOTION))
    # Coverage extras: a stereo clip, the longest clip (cropped), and the shortest clip (padded).
    remaining = sorted((r for r in rows if r not in chosen), key=lambda r: r["relative_path"])
    stereo = [r for r in remaining if r["channels"] == "2"]
    by_duration = sorted(remaining, key=lambda r: float(r["duration_seconds"]))
    extras = []
    if stereo:
        extras.append(rng.choice(stereo))
    extras.append(by_duration[-1])
    extras.append(by_duration[0])
    extras.append(rng.choice(remaining))
    for extra in extras[:EXTRA_CLIPS]:
        if extra not in chosen:
            chosen.append(extra)
    return chosen


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = select_clips()
    model, _, _, version = load_prediction_resources()

    waveforms, logmels, normalized, probabilities, class_indices, metadata = [], [], [], [], [], []
    for row in clips:
        path = ROOT / row["relative_path"]
        waveform, audit = preprocess_audio_file(path, load_preprocessing_config())
        logmel = extract_log_mel_spectrogram(waveform, config=load_feature_config())
        feature, _ = prepare_audio_file(path)
        probs = np.asarray(model(feature, training=False).numpy(), dtype=np.float32)[0]
        result = predict_audio_file(path)  # The real API-facing result, used as the reference.
        assert result["class_index"] == int(np.argmax(probs)), "feature path disagrees with predictor"
        waveforms.append(waveform)
        logmels.append(logmel)
        normalized.append(feature[0, :, :, 0])
        probabilities.append(probs)
        class_indices.append(result["class_index"])
        metadata.append(
            {
                "relative_path": row["relative_path"].replace("\\", "/"),
                "actor_id": row["actor_id"],
                "split": row["split"],
                "emotion": row["emotion"],
                "channels": int(row["channels"]),
                "duration_seconds": float(row["duration_seconds"]),
                "predicted_emotion": result["emotion"],
                "confidence": result["confidence"],
                "final_action": audit["final_action"],
                "sha256": sha256(path),
            }
        )

    np.savez_compressed(
        OUT_DIR / "golden_reference.npz",
        waveform=np.stack(waveforms).astype(np.float32),
        log_mel_db=np.stack(logmels).astype(np.float32),
        normalized_feature=np.stack(normalized).astype(np.float32),
        probabilities=np.stack(probabilities).astype(np.float32),
        class_index=np.asarray(class_indices, dtype=np.int64),
    )
    summary = {
        "description": "Golden reference produced by the TensorFlow/librosa inference path.",
        "model_identifier": MODEL_IDENTIFIER,
        "model_version": version,
        "model_sha256": sha256(INFERENCE_ARTIFACT_DIR / "cnn_reduced_regularization.keras"),
        "seed": SEED,
        "splits_used": sorted(ALLOWED_SPLITS),
        "clip_count": len(clips),
        "arrays": {
            "waveform": [len(clips), 56000],
            "log_mel_db": [len(clips), 64, 219],
            "normalized_feature": [len(clips), 64, 219],
            "probabilities": [len(clips), 8],
            "class_index": [len(clips)],
        },
        "clips": metadata,
    }
    (OUT_DIR / "golden_reference.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(clips)} golden clips to {OUT_DIR}")
    for item in metadata:
        print(f"{item['actor_id']:>2} {item['split']:<10} {item['emotion']:<9} -> {item['predicted_emotion']:<9} {item['confidence']:.4f}  {item['final_action']}")


if __name__ == "__main__":
    main()
