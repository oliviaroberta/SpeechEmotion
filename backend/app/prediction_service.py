"""Adapter for the frozen local audio-prediction pipeline (TensorFlow-free).

SER_MODEL selects the model:
  wav2vec2 (default): frozen Wav2Vec2-base features (int8-conv ONNX) with a logistic-regression classifier.
  cnn               : the previously deployed reduced-regularisation CNN (ONNX), kept for fallback.
Both paths use numpy and ONNX Runtime only; nothing here imports TensorFlow, torch, transformers,
librosa, scipy, numba or scikit-learn.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

import soundfile as sf

MODEL_CHOICES = ("wav2vec2", "cnn")
DEFAULT_MODEL = "wav2vec2"


class PredictionInputUnavailableError(ValueError):
    """The submitted recording cannot be processed as valid audio."""


class PredictionArtifactsUnavailableError(RuntimeError):
    """The selected model or its required data is unavailable."""


PredictionFunction = Callable[[Path], dict[str, Any]]


def selected_model() -> str:
    """Return the configured model. Raises ValueError for unknown values (checked at app start-up)."""
    value = os.environ.get("SER_MODEL", DEFAULT_MODEL).strip().lower() or DEFAULT_MODEL
    if value not in MODEL_CHOICES:
        raise ValueError(f"SER_MODEL must be one of {', '.join(MODEL_CHOICES)}; got {value!r}.")
    return value


def active_labels() -> dict[str, Any]:
    """Labels and label set for the configured model."""
    if selected_model() == "cnn":
        return {"labels": ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"], "label_set": "8", "model": "cnn"}
    from ml.src.wav2vec2_inference import classes_for, selected_label_set

    label_set = selected_label_set()
    return {"labels": list(classes_for(label_set)), "label_set": label_set, "model": "wav2vec2"}


def predict_audio(path: Path) -> dict[str, Any]:
    """Run local inference on one WAV file with the configured model."""
    from ml.src.light_features import FeatureArtifactError, FeatureInputError

    if selected_model() == "cnn":
        from ml.src.light_inference import LightPredictionError, predict_wav

        artifact_errors: tuple[type[BaseException], ...] = (FeatureArtifactError, LightPredictionError, OSError)
    else:
        from ml.src.wav2vec2_inference import Wav2Vec2PredictionError as LightPredictionError
        from ml.src.wav2vec2_inference import predict_wav

        artifact_errors = (FeatureArtifactError, LightPredictionError, OSError)

    try:
        return predict_wav(path)
    except (FeatureInputError, sf.LibsndfileError) as error:
        raise PredictionInputUnavailableError("The uploaded audio could not be processed.") from error
    except artifact_errors as error:
        logging.getLogger("ser.model").error("Model artifact error: %s", error)
        raise PredictionArtifactsUnavailableError("Prediction artifacts are unavailable or invalid.") from error
