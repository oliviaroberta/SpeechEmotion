"""TensorFlow-free, torch-free, librosa-free inference with the frozen Wav2Vec2-base features.

Pipeline at runtime:
  1. light_features: resample to 16 kHz, mono, trim leading and trailing silence
  2. inference windows: one 3.5 s window if the speech fits, otherwise 50%-overlapping 3.5 s windows
  3. per window: zero-mean/unit-variance normalisation (numpy), ONNX int8 encoder (conv front-end fp32),
     average over the 13 layers' time-means -> 768-d feature
  4. standard scaler + logistic regression as numpy arrays -> softmax per window
  5. probabilities averaged over windows

Label sets (SER_LABEL_SET):
  "5" (default): neutral, happy, sad, angry, surprised   -> wav2vec2_classifier_5class.npz
  "8":           the previous 8-class model              -> wav2vec2_classifier.npz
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
LABEL_SETS = {
    "5": ("neutral", "happy", "sad", "angry", "surprised"),
    "8": ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"),
}
CLASSIFIER_ENTRY = {"5": "wav2vec2_classifier_5class_npz", "8": "wav2vec2_classifier_npz"}
DEFAULT_LABEL_SET = "5"
MODEL_IDENTIFIER = "wav2vec2_base_layer_average_logreg"
MODEL_VERSION = "1.0.0"

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
LFS_HELP = (
    "The model file is a Git LFS pointer, not the model. Enable Git LFS for this Vercel project "
    "(Project Settings > Git > Git LFS), redeploy, and make sure the build fetches LFS objects."
)

_lock = threading.Lock()
_session: Any | None = None
_classifiers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


class Wav2Vec2PredictionError(RuntimeError):
    """The Wav2Vec2 artifacts are missing, altered, or inconsistent."""


def selected_label_set() -> str:
    value = os.environ.get("SER_LABEL_SET", DEFAULT_LABEL_SET).strip() or DEFAULT_LABEL_SET
    if value not in LABEL_SETS:
        raise Wav2Vec2PredictionError(f"SER_LABEL_SET must be one of {', '.join(LABEL_SETS)}; got {value!r}.")
    return value


def classes_for(label_set: str | None = None) -> tuple[str, ...]:
    return LABEL_SETS[label_set or selected_label_set()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entry(name: str) -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["artifacts"][name]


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
    selected_label_set()
    _located_path("wav2vec2_encoder_onnx")
    _located_path(CLASSIFIER_ENTRY[selected_label_set()])


def _verified_path(name: str) -> Path:
    path = _located_path(name)
    entry = _entry(name)
    if _sha256(path) != entry["sha256"]:
        raise Wav2Vec2PredictionError(f"Hash mismatch for {path.name}; the artifact has changed.")
    return path


def _load_session() -> None:
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = int(os.environ.get("SER_ONNX_THREADS", "4"))
            _session = ort.InferenceSession(str(_verified_path("wav2vec2_encoder_onnx")), sess_options=options, providers=["CPUExecutionProvider"])


def _load_classifier(label_set: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with _lock:
        if label_set not in _classifiers:
            with np.load(_verified_path(CLASSIFIER_ENTRY[label_set])) as data:
                mean = np.asarray(data["scaler_mean"], dtype=np.float64)
                scale = np.asarray(data["scaler_scale"], dtype=np.float64)
                coef = np.asarray(data["coef"], dtype=np.float64)
                intercept = np.asarray(data["intercept"], dtype=np.float64)
                classes = tuple(str(c) for c in data["classes"])
            expected = LABEL_SETS[label_set]
            if coef.shape != (len(expected), 768) or classes != expected:
                raise Wav2Vec2PredictionError("Classifier artifact does not match the selected label set.")
            _classifiers[label_set] = (mean, scale, coef, intercept)
    return _classifiers[label_set]


def normalise(waveform: np.ndarray) -> np.ndarray:
    """Per-clip zero-mean, unit-variance normalisation (Wav2Vec2 feature-extractor default)."""
    x = np.asarray(waveform, dtype=np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def classifier_probabilities(features: np.ndarray, label_set: str | None = None) -> np.ndarray:
    """Standard scaler, then logistic regression as a matrix product and softmax (numpy only)."""
    mean, scale, coef, intercept = _load_classifier(label_set or selected_label_set())
    z = (np.asarray(features, dtype=np.float64) - mean) / scale
    logits = z @ coef.T + intercept
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def embed(waveform: np.ndarray) -> np.ndarray:
    """Average over the 13 layers of the time-mean, from the ONNX encoder, for one 56,000-sample window."""
    _load_session()
    out = _session.run(None, {"input_values": normalise(waveform)[None, :]})[0]  # (13, 1, 768)
    return out[:, 0, :].mean(axis=0).astype(np.float64)


UNCERTAINTY_CONFIG = ROOT / "ml" / "config" / "uncertainty.json"


def uncertainty_threshold() -> float:
    """Top-probability threshold below which the answer is shown as 'not sure' (chosen from CV, see the config file)."""
    return float(json.loads(UNCERTAINTY_CONFIG.read_text(encoding="utf-8"))["threshold"])


def _result(probs: np.ndarray, label_set: str) -> dict[str, Any]:
    labels = LABEL_SETS[label_set]
    index = int(np.argmax(probs))
    return {
        "emotion": labels[index],
        "class_index": index,
        "confidence": float(probs[index]),
        "probabilities": {label: float(probs[i]) for i, label in enumerate(labels)},
        "uncertain": bool(probs[index] < uncertainty_threshold()),
        "model": {"identifier": MODEL_IDENTIFIER, "version": MODEL_VERSION},
    }


def predict_waveform(waveform: np.ndarray, label_set: str | None = None) -> dict[str, Any]:
    """One fitted 3.5 s waveform (as preprocess_waveform returns it). Used for golden and parity checks."""
    chosen = label_set or selected_label_set()
    probs = classifier_probabilities(embed(waveform)[None, :], chosen)[0]
    return _result(probs, chosen)


def windowing_enabled() -> bool:
    """Windowing (trim silence, average over 3.5 s windows) is off by default: the check on the golden clips was not stable."""
    return os.environ.get("SER_WINDOWING", "0").strip() == "1"


def predict_samples(samples: np.ndarray, sample_rate: int, label_set: str | None = None) -> dict[str, Any]:
    """The inference path. Default: the shipped single 3.5 s window. With SER_WINDOWING=1: trim, then average over windows."""
    from ml.src import light_features

    chosen = label_set or selected_label_set()
    if not windowing_enabled():
        return predict_waveform(light_features.preprocess_waveform(samples, sample_rate), chosen)
    trimmed = light_features.trimmed_mono_16k(samples, sample_rate)
    windows = light_features.inference_windows(trimmed)
    features = np.stack([embed(window) for window in windows])
    probs = classifier_probabilities(features, chosen).mean(axis=0)
    return _result(probs, chosen)


def predict_wav(path: str | Path) -> dict[str, Any]:
    from ml.src.light_features import read_wav

    samples, rate = read_wav(path)
    return predict_samples(samples, rate)
