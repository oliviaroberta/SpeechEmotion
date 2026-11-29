"""Evaluate a model on labelled browser recordings in recordings/ (never used for training).

Each file name must start with the emotion, for example angry_olivia_01.wav,
happy_olivia_02.mp3 or sad_olivia_03.m4a. Accepted formats: WAV, MP3, FLAC, OGG,
Opus (read with libsndfile) and M4A, AAC (need ffmpeg on PATH).

Features come from the deployed code (ml/src/light_features.py), so a candidate
is scored exactly as the app would score it, once its spec says how to normalise.

Usage (project root):
    .venv\\Scripts\\python.exe ml\\experiments\\retrain\\evaluate_recordings.py --spec ml\\metadata\\retrain\\specs\\current.json

With no --spec, the currently deployed model is used.

Reported:
  * 8-class accuracy and macro-F1, the per-emotion results, and the confusion matrix
  * the 5-class restricted result: neutral = neutral + calm; fearful and disgust
    recordings are dropped; probabilities are renormalised over the 5 classes
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from common import CLASS_ORDER, METADATA, RECORDINGS, ROOT, confusion, macro_f1  # noqa: E402

from ml.src import light_features  # noqa: E402

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac"}
FFMPEG_EXTENSIONS = {".m4a", ".aac"}
RESTRICTED_CLASSES = ("neutral", "happy", "sad", "angry", "surprised")
DEPLOYED_SPEC = {
    "name": "deployed_reduced_regularization_cnn",
    "onnx_path": "ml/artifacts/inference/cnn_reduced_regularization.onnx",
    "normalisation": {"mode": "global", "stats_path": "ml/artifacts/inference/normalization.npz"},
}


def load_spec(path: Path | None) -> dict:
    if path is None:
        return DEPLOYED_SPEC
    return json.loads(path.read_text(encoding="utf-8"))


def read_audio(path: Path, work: Path) -> tuple[np.ndarray, int]:
    if path.suffix.lower() in FFMPEG_EXTENSIONS:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is not installed. Install it with: winget install --id Gyan.FFmpeg  (then reopen PowerShell)")
        converted = work / f"{path.stem}.wav"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), str(converted)], check=True)
        path = converted
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    return samples, int(rate)


def normalise(logmel: np.ndarray, spec: dict) -> np.ndarray:
    mode = spec["normalisation"]["mode"]
    if mode == "global":
        stats = np.load(ROOT / spec["normalisation"]["stats_path"])
        normalised = (logmel - stats["mean"][:, None]) / stats["std"][:, None]
    elif mode == "per_utterance":
        normalised = (logmel - logmel.mean(axis=1, keepdims=True)) / np.maximum(logmel.std(axis=1, keepdims=True), 1.0)
    else:
        raise ValueError(f"unknown normalisation mode: {mode}")
    return np.ascontiguousarray(normalised, dtype=np.float32)[None, :, :, None]


def restricted_scores(probabilities: np.ndarray) -> np.ndarray:
    """Map the 8-class probabilities to the 5-class space and renormalise."""
    index = {label: i for i, label in enumerate(CLASS_ORDER)}
    merged = np.stack(
        [
            probabilities[:, index["neutral"]] + probabilities[:, index["calm"]],
            probabilities[:, index["happy"]],
            probabilities[:, index["sad"]],
            probabilities[:, index["angry"]],
            probabilities[:, index["surprised"]],
        ],
        axis=1,
    )
    return merged / np.maximum(merged.sum(axis=1, keepdims=True), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, default=None, help="JSON spec of the model to evaluate (default: deployed model)")
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    args = parser.parse_args()

    import onnxruntime as ort

    spec = load_spec(args.spec)
    use_wav2vec2 = spec.get("model_type") == "wav2vec2"
    if use_wav2vec2:
        from ml.src import wav2vec2_inference as w2v
    else:
        session = ort.InferenceSession(str(ROOT / spec["onnx_path"]), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

    if not args.recordings.is_dir():
        raise SystemExit(f"No recordings folder at {args.recordings}. Create it and put the labelled files there.")
    files = sorted(p for p in args.recordings.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS)
    if not files:
        raise SystemExit(f"No audio files found in {args.recordings}.")

    rows, skipped = [], []
    with tempfile.TemporaryDirectory() as work_dir:
        work = Path(work_dir)
        for path in files:
            label = path.stem.split("_")[0].lower()
            if label not in CLASS_ORDER:
                skipped.append((path.name, "file name must start with one of: " + ", ".join(CLASS_ORDER)))
                continue
            try:
                samples, rate = read_audio(path, work)
                waveform = light_features.preprocess_waveform(samples, rate)
                if use_wav2vec2:
                    probabilities = w2v.classifier_probabilities(w2v.embed(waveform)[None, :])[0]
                else:
                    logmel = light_features.log_mel_spectrogram(waveform)
                    probabilities = session.run(None, {input_name: normalise(logmel, spec)})[0][0]
            except Exception as error:  # noqa: BLE001 - report and continue with the other files
                skipped.append((path.name, str(error)))
                continue
            rows.append({"file": path.name, "label": label, "probabilities": probabilities})

    if not rows:
        raise SystemExit("No recordings could be scored. Problems:\n" + "\n".join(f"  {n}: {m}" for n, m in skipped))

    labels = np.array([CLASS_ORDER.index(r["label"]) for r in rows])
    probs = np.stack([r["probabilities"] for r in rows])
    preds = probs.argmax(axis=1)
    accuracy = float(np.mean(preds == labels))
    macro = macro_f1(labels, preds)
    per_emotion = {}
    for emotion in CLASS_ORDER:
        mask = labels == CLASS_ORDER.index(emotion)
        per_emotion[emotion] = {"count": int(mask.sum()), "accuracy": float(np.mean(preds[mask] == labels[mask])) if mask.any() else None}

    keep = np.array([r["label"] not in ("fearful", "disgust") for r in rows])
    restricted_labels = np.array([RESTRICTED_CLASSES.index("neutral" if rows[i]["label"] in ("neutral", "calm") else rows[i]["label"]) for i in np.flatnonzero(keep)])
    restricted_probs = restricted_scores(probs[keep])
    restricted_preds = restricted_probs.argmax(axis=1)
    restricted = {
        "count": int(keep.sum()),
        "accuracy": float(np.mean(restricted_preds == restricted_labels)) if keep.any() else None,
        "macro_f1": macro_f1(restricted_labels, restricted_preds, classes=5) if keep.any() else None,
        "classes": list(RESTRICTED_CLASSES),
    }

    print(f"Model: {spec['name']}")
    print(f"Scored {len(rows)} recordings ({len(skipped)} skipped)")
    print(f"8-class accuracy {accuracy:.4f}, macro-F1 {macro:.4f}")
    print(f"5-class restricted accuracy {restricted['accuracy']}, macro-F1 {restricted['macro_f1']} on {restricted['count']} recordings")
    print("Per emotion:")
    for emotion, value in per_emotion.items():
        print(f"  {emotion:9s} n={value['count']:3d} accuracy={value['accuracy'] if value['accuracy'] is None else round(value['accuracy'], 4)}")
    print("Confusion matrix (rows = true, columns = predicted), order:", ", ".join(CLASS_ORDER))
    print(confusion(labels, preds))
    for name, reason in skipped:
        print(f"SKIPPED {name}: {reason}")

    report = {
        "model": spec["name"],
        "recordings_folder": "recordings (not committed)",
        "scored": len(rows),
        "skipped": [{"file": n, "reason": m} for n, m in skipped],
        "accuracy_8class": accuracy,
        "macro_f1_8class": macro,
        "per_emotion": per_emotion,
        "confusion_8class": confusion(labels, preds).tolist(),
        "restricted_5class": restricted,
        "class_order": list(CLASS_ORDER),
    }
    out = METADATA / "recordings_eval" / f"{spec['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
