from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import prediction_service
from backend.app.main import create_app

ENV_KEYS = ("SER_MODEL", "SER_ENVIRONMENT", "DEMO_USERNAME", "DEMO_PASSWORD", "AUTH_SECRET")


def _env(**overrides: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in ENV_KEYS}
    env.update(overrides)
    return env


class ModelSelectionTests(unittest.TestCase):
    def test_default_model_is_wav2vec2(self) -> None:
        with patch.dict(os.environ, _env(), clear=True):
            self.assertEqual(prediction_service.selected_model(), "wav2vec2")

    def test_cnn_can_be_selected_as_fallback(self) -> None:
        with patch.dict(os.environ, _env(SER_MODEL="CNN"), clear=True):
            self.assertEqual(prediction_service.selected_model(), "cnn")

    def test_unknown_model_fails_at_start_up(self) -> None:
        with patch.dict(os.environ, _env(SER_MODEL="resnet"), clear=True):
            with self.assertRaises(ValueError) as raised:
                create_app()
        self.assertIn("SER_MODEL must be one of wav2vec2, cnn", str(raised.exception))

    def test_git_lfs_pointer_in_production_fails_start_up_with_a_clear_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            from ml.src import wav2vec2_inference as w2v

            folder = Path(directory)
            (folder / "wav2vec2_encoder_int8conv.onnx").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
            (folder / "wav2vec2_classifier.npz").write_bytes(b"placeholder")
            env = _env(SER_MODEL="wav2vec2", SER_ENVIRONMENT="production", DEMO_USERNAME="u", DEMO_PASSWORD="p", AUTH_SECRET="x" * 40)
            with patch.dict(os.environ, env, clear=True), patch.object(w2v, "INFERENCE_DIR", folder):
                with self.assertRaises(w2v.Wav2Vec2PredictionError) as raised:
                    create_app()
        self.assertIn("Git LFS pointer", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
