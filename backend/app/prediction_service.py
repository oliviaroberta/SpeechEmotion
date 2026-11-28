"""Adapter for the frozen local audio-prediction pipeline (TensorFlow-free).

Uses ml/src/light_inference.py: numpy audio features plus ONNX Runtime. Nothing
here imports TensorFlow, librosa, scipy or numba.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import soundfile as sf


class PredictionInputUnavailableError(ValueError):
    """The submitted recording cannot be processed as valid audio."""


class PredictionArtifactsUnavailableError(RuntimeError):
    """The selected model or its required normalization data is unavailable."""


PredictionFunction = Callable[[Path], dict[str, Any]]


def predict_audio(path: Path) -> dict[str, Any]:
    """Run local inference on one WAV file."""
    from ml.src.light_features import FeatureArtifactError, FeatureInputError
    from ml.src.light_inference import LightPredictionError, predict_wav

    try:
        return predict_wav(path)
    except (FeatureInputError, sf.LibsndfileError) as error:
        raise PredictionInputUnavailableError("The uploaded audio could not be processed.") from error
    except (FeatureArtifactError, LightPredictionError, OSError) as error:
        raise PredictionArtifactsUnavailableError("Prediction artifacts are unavailable or invalid.") from error
