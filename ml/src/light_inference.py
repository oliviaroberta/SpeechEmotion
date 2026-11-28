"""TensorFlow-free inference for the frozen CNN (ONNX Runtime + numpy).

This module must not import TensorFlow, librosa, scipy, numba or scikit-learn.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "inference"
MANIFEST_PATH = INFERENCE_ARTIFACT_DIR / "manifest.json"
MODEL_CONFIG_PATH = ROOT / "ml" / "config" / "cnn_reduced_regularization.json"
MODEL_IDENTIFIER = "cnn_reduced_regularization_no_dropout"
EXPECTED_CLASSES = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
EXPECTED_FEATURE_SHAPE = (64, 219, 1)

_lock = threading.Lock()
_session: Any | None = None
_session_version: str | None = None


class LightPredictionError(RuntimeError):
    """Raised when the ONNX inference contract is broken."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_entry(name: str) -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["artifacts"][name]


def _load_session() -> tuple[Any, str]:
    """Create one ONNX Runtime session, verifying the artifact hash first."""
    global _session, _session_version
    with _lock:
        if _session is None:
            import onnxruntime as ort

            entry = _manifest_entry("onnx_model")
            path = INFERENCE_ARTIFACT_DIR / entry["filename"]
            if not path.is_file():
                raise LightPredictionError(f"ONNX model is missing: {path}")
            if _sha256(path) != entry["sha256"]:
                raise LightPredictionError("ONNX model hash does not match ml/artifacts/inference/manifest.json.")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            _session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
            _session_version = str(config["version"])
    return _session, _session_version


def clear_session_cache() -> None:
    global _session, _session_version
    with _lock:
        _session = None
        _session_version = None


def run_model(features: np.ndarray) -> np.ndarray:
    """Return softmax probabilities for normalized features shaped (N, 64, 219, 1)."""
    session, _ = _load_session()
    batch = np.ascontiguousarray(features, dtype=np.float32)
    if batch.ndim != 4 or batch.shape[1:] != EXPECTED_FEATURE_SHAPE:
        raise LightPredictionError(f"Expected features shaped (N, 64, 219, 1), got {batch.shape}.")
    return np.asarray(session.run(None, {session.get_inputs()[0].name: batch})[0], dtype=np.float32)


def predict_wav(path: str | Path) -> dict[str, Any]:
    """Predict one PCM_16 WAV recording with no TensorFlow, librosa or scipy."""
    from .light_features import features_from_wav

    _, model_input = features_from_wav(path)
    return build_prediction_result(run_model(model_input))


def main() -> None:
    """Command-line entry point: python -m ml.src.light_inference <recording.wav>."""
    import argparse

    parser = argparse.ArgumentParser(description="Run one local prediction with the TensorFlow-free CNN.")
    parser.add_argument("audio_path", type=Path, help="Path to a readable PCM_16 WAV file.")
    arguments = parser.parse_args()
    print(json.dumps(predict_wav(arguments.audio_path), indent=2, sort_keys=True))


def build_prediction_result(probabilities: np.ndarray) -> dict[str, Any]:
    """Build the same result dictionary as ml/src/predict_audio.py for one recording."""
    _, version = _load_session()
    values = np.asarray(probabilities, dtype=np.float32)
    if values.shape == (1, len(EXPECTED_CLASSES)):
        values = values[0]
    if values.shape != (len(EXPECTED_CLASSES),) or not np.isfinite(values).all():
        raise LightPredictionError("Model output must contain eight finite probabilities for one recording.")
    if not np.allclose(float(values.sum()), 1.0, rtol=0, atol=1e-6):
        raise LightPredictionError("Model output probabilities do not sum to one.")
    index = int(np.argmax(values))
    return {
        "emotion": EXPECTED_CLASSES[index],
        "class_index": index,
        "confidence": float(values[index]),
        "probabilities": {label: float(values[i]) for i, label in enumerate(EXPECTED_CLASSES)},
        "model": {"identifier": MODEL_IDENTIFIER, "version": version},
    }


if __name__ == "__main__":
    main()
