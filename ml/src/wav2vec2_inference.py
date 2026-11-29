"""TensorFlow-free, torch-free, librosa-free inference with the frozen Wav2Vec2-base features.

Pipeline (all at runtime):
  1. light_features.preprocess_waveform   (deployed numpy/soxr preprocessing, 3.5 s)
  2. zero-mean / unit-variance normalisation (numpy, same as the Wav2Vec2 feature extractor)
  3. ONNX Runtime encoder that returns the time-mean of each of the 13 hidden layers
  4. average over the 13 layers -> 768-d feature
  5. standard scaler + logistic regression written as numpy arrays -> softmax

Artifacts and their SHA-256 hashes are listed in ml/artifacts/inference/manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_DIR = ROOT / "ml" / "artifacts" / "inference"
MANIFEST_PATH = INFERENCE_DIR / "manifest.json"
EXPECTED_CLASSES = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
MODEL_IDENTIFIER = "wav2vec2_base_layer_average_logreg"
MODEL_VERSION = "1.0.0"

_lock = threading.Lock()
_session: Any | None = None
_classifier: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None


class Wav2Vec2PredictionError(RuntimeError):
    """The Wav2Vec2 artifacts are missing, altered, or inconsistent."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entry(name: str) -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["artifacts"][name]


LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
LFS_HELP = (
    "The model file is a Git LFS pointer, not the model. Enable Git LFS for this Vercel project "
    "(Project Settings > Git > Git LFS), redeploy, and make sure the build fetches LFS objects."
)


def _located_path(name: str) -> Path:
    """Cheap checks: file exists, is not a Git LFS pointer, and has the expected size."""
    entry = _entry(name)
    path = INFERENCE_DIR / entry["filename"]
    if not path.is_file():
        raise Wav2Vec2PredictionError(f"Missing artifact: {path.name}")
    with path.open("rb") as handle:
        head = handle.read(64)
    if head.startswith(LFS_POINTER_PREFIX):
        raise Wav2Vec2PredictionError(f"{path.name}: {LFS_HELP}")
    if path.stat().st_size != entry["size_bytes"]:
        raise Wav2Vec2PredictionError(f"{path.name} has {path.stat().st_size} bytes, expected {entry['size_bytes']}. The file is incomplete or altered.")
    return path


def check_artifacts_present() -> None:
    """Called at app start-up so a bad deployment fails loudly with the reason in the logs."""
    for name in ("wav2vec2_encoder_onnx", "wav2vec2_classifier_npz"):
        _located_path(name)


def _verified_path(name: str) -> Path:
    path = _located_path(name)
    entry = _entry(name)
    if _sha256(path) != entry["sha256"]:
        raise Wav2Vec2PredictionError(f"Hash mismatch for {path.name}; the artifact has changed.")
    return path


def _load() -> None:
    global _session, _classifier
    with _lock:
        if _session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = int(os.environ.get("SER_ONNX_THREADS", "4"))
            _session = ort.InferenceSession(str(_verified_path("wav2vec2_encoder_onnx")), sess_options=options, providers=["CPUExecutionProvider"])
        if _classifier is None:
            with np.load(_verified_path("wav2vec2_classifier_npz")) as data:
                mean = np.asarray(data["scaler_mean"], dtype=np.float64)
                scale = np.asarray(data["scaler_scale"], dtype=np.float64)
                coef = np.asarray(data["coef"], dtype=np.float64)
                intercept = np.asarray(data["intercept"], dtype=np.float64)
                classes = [str(c) for c in data["classes"]]
            if coef.shape != (8, 768) or list(classes) != list(EXPECTED_CLASSES):
                raise Wav2Vec2PredictionError("Classifier artifact does not match the expected 8 classes and 768 features.")
            _classifier = (mean, scale, coef, intercept)


def normalise(waveform: np.ndarray) -> np.ndarray:
    """Per-clip zero-mean, unit-variance normalisation (Wav2Vec2 feature-extractor default)."""
    x = np.asarray(waveform, dtype=np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def classifier_probabilities(features: np.ndarray) -> np.ndarray:
    """Standard scaler, then logistic regression as a matrix product and softmax (numpy only)."""
    _load()
    mean, scale, coef, intercept = _classifier  # type: ignore[misc]
    z = (np.asarray(features, dtype=np.float64) - mean) / scale
    logits = z @ coef.T + intercept
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def embed(waveform: np.ndarray) -> np.ndarray:
    """Average over the 13 layers of the time-mean, from the ONNX encoder."""
    _load()
    out = _session.run(None, {"input_values": normalise(waveform)[None, :]})[0]  # (13, 1, 768)
    return out[:, 0, :].mean(axis=0).astype(np.float64)


def predict_waveform(waveform: np.ndarray) -> dict[str, Any]:
    """Return the same result dictionary as the CNN path."""
    probs = classifier_probabilities(embed(waveform)[None, :])[0]
    index = int(np.argmax(probs))
    return {
        "emotion": EXPECTED_CLASSES[index],
        "class_index": index,
        "confidence": float(probs[index]),
        "probabilities": {label: float(probs[i]) for i, label in enumerate(EXPECTED_CLASSES)},
        "model": {"identifier": MODEL_IDENTIFIER, "version": MODEL_VERSION},
    }


def predict_wav(path: str | Path) -> dict[str, Any]:
    from ml.src.light_features import read_wav, preprocess_waveform

    samples, rate = read_wav(path)
    return predict_waveform(preprocess_waveform(samples, rate))
