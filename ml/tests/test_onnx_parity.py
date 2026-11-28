"""Parity of the TensorFlow-free inference path against the TensorFlow golden reference.

Phase 2 (ONNX model on golden normalized features) and Phase 3 (numpy audio
path from the RAVDESS WAV files, then ONNX) are both checked here.
RAVDESS raw audio is git-ignored, so the WAV-based tests skip when it is absent.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from ml.src import light_features, light_inference

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "ml" / "tests" / "golden"
GOLDEN_NPZ = GOLDEN_DIR / "golden_reference.npz"
GOLDEN_JSON = GOLDEN_DIR / "golden_reference.json"
PROBABILITY_TOLERANCE = 1e-4
LOGMEL_TOLERANCE = 1e-3
WAVEFORM_TOLERANCE = 1e-5


class OnnxModelParityTests(unittest.TestCase):
    """Phase 2: the ONNX model alone, on the TensorFlow golden normalized features."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = np.load(GOLDEN_NPZ)

    def test_onnx_matches_tensorflow_golden_probabilities(self) -> None:
        features = self.golden["normalized_feature"][..., None]
        probabilities = light_inference.run_model(features)
        expected = self.golden["probabilities"]
        self.assertEqual(probabilities.shape, expected.shape)
        self.assertLess(float(np.max(np.abs(probabilities - expected))), PROBABILITY_TOLERANCE)

    def test_onnx_predicts_same_class_for_every_golden_clip(self) -> None:
        features = self.golden["normalized_feature"][..., None]
        predicted = light_inference.run_model(features).argmax(axis=1)
        np.testing.assert_array_equal(predicted, self.golden["class_index"])

    def test_session_loads_and_reports_model_version(self) -> None:
        _, version = light_inference._load_session()
        self.assertEqual(version, "1.0.0")


class LightPipelineParityTests(unittest.TestCase):
    """Phase 3: numpy audio path from WAV, compared with the TensorFlow/librosa golden arrays."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = np.load(GOLDEN_NPZ)
        cls.clips = json.loads(GOLDEN_JSON.read_text(encoding="utf-8"))["clips"]
        missing = [c["relative_path"] for c in cls.clips if not (ROOT / c["relative_path"]).is_file()]
        if missing:
            raise unittest.SkipTest(f"RAVDESS golden WAVs not present locally (first: {missing[0]})")

    def test_waveform_matches_golden(self) -> None:
        worst = 0.0
        for index, clip in enumerate(self.clips):
            waveform, _ = light_features.features_from_wav(ROOT / clip["relative_path"])
            worst = max(worst, float(np.max(np.abs(waveform - self.golden["waveform"][index]))))
        self.assertLess(worst, WAVEFORM_TOLERANCE)

    def test_logmel_matches_golden_within_tolerance(self) -> None:
        worst = 0.0
        for index, clip in enumerate(self.clips):
            waveform, _ = light_features.features_from_wav(ROOT / clip["relative_path"])
            log_mel = light_features.log_mel_spectrogram(waveform)
            self.assertEqual(log_mel.shape, (64, 219))
            worst = max(worst, float(np.max(np.abs(log_mel - self.golden["log_mel_db"][index]))))
        self.assertLess(worst, LOGMEL_TOLERANCE)

    def test_predictions_and_probabilities_match_golden(self) -> None:
        for index, clip in enumerate(self.clips):
            result = light_inference.predict_wav(ROOT / clip["relative_path"])
            self.assertEqual(result["class_index"], int(self.golden["class_index"][index]), clip["relative_path"])
            probs = np.array([result["probabilities"][k] for k in light_inference.EXPECTED_CLASSES])
            self.assertLess(float(np.max(np.abs(probs - self.golden["probabilities"][index]))), PROBABILITY_TOLERANCE, clip["relative_path"])
            self.assertEqual(result["model"], {"identifier": "cnn_reduced_regularization_no_dropout", "version": "1.0.0"})


if __name__ == "__main__":
    unittest.main()
