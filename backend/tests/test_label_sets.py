from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.main import create_app, get_prediction_function
from backend.app.schemas import PredictionResponse
from backend.app.auth import create_token
from backend.tests.test_predict import wav_bytes

ENV_KEYS = ("SER_MODEL", "SER_LABEL_SET", "SER_ENVIRONMENT", "DEMO_USERNAME", "DEMO_PASSWORD", "AUTH_SECRET", "SER_WINDOWING")
FIVE = ("neutral", "happy", "sad", "angry", "surprised")
FIVE_RESULT = {"emotion": "happy", "class_index": 1, "confidence": 0.6,
               "probabilities": {"neutral": 0.2, "happy": 0.6, "sad": 0.1, "angry": 0.05, "surprised": 0.05},
               "model": {"identifier": "wav2vec2_base_layer_average_logreg", "version": "1.0.0"}}


def _env(**overrides: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in ENV_KEYS}
    env.update(overrides)
    return env


class LabelSetTests(unittest.TestCase):
    def test_five_class_response_is_accepted(self) -> None:
        self.assertEqual(PredictionResponse.model_validate(FIVE_RESULT).emotion, "happy")

    def test_inconsistent_responses_are_rejected(self) -> None:
        bad_index = dict(FIVE_RESULT, class_index=0)
        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate(bad_index)
        not_summing = dict(FIVE_RESULT, probabilities=dict(FIVE_RESULT["probabilities"], happy=0.9))
        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate(not_summing)
        wrong_size = dict(FIVE_RESULT, probabilities={"happy": 0.5, "sad": 0.5})
        with self.assertRaises(ValidationError):
            PredictionResponse.model_validate(wrong_size)

    def test_labels_endpoint_reports_five_by_default(self) -> None:
        with patch.dict(os.environ, _env(), clear=True):
            client = TestClient(create_app())
            body = client.get("/api/v1/labels").json()
        self.assertEqual(body, {"labels": list(FIVE), "label_set": "5", "model": "wav2vec2"})

    def test_eight_class_fallback_reports_eight_labels(self) -> None:
        with patch.dict(os.environ, _env(SER_LABEL_SET="8"), clear=True):
            body = TestClient(create_app()).get("/api/v1/labels").json()
        self.assertEqual(len(body["labels"]), 8)
        self.assertEqual(body["label_set"], "8")

    def test_cnn_with_five_labels_fails_at_start_up(self) -> None:
        with patch.dict(os.environ, _env(SER_MODEL="cnn", SER_LABEL_SET="5"), clear=True):
            with self.assertRaises(RuntimeError) as raised:
                create_app()
        self.assertIn("8 emotions", str(raised.exception))

    def test_predict_returns_five_labels_through_the_api(self) -> None:
        with patch.dict(os.environ, _env(DEMO_USERNAME="demo", DEMO_PASSWORD="demo123", AUTH_SECRET="s" * 40), clear=True):
            application = create_app()
            application.dependency_overrides[get_prediction_function] = lambda: (lambda path: dict(FIVE_RESULT))
            client = TestClient(application)
            token, _ = create_token("demo", "s" * 40)
            response = client.post("/api/v1/predict", files={"file": ("a.wav", wav_bytes(), "audio/wav")}, headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(list(response.json()["probabilities"]), list(FIVE))


if __name__ == "__main__":
    unittest.main()
