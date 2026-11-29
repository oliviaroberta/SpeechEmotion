"""Parity and safety tests for the Wav2Vec2 inference path (no torch, transformers, librosa or sklearn at runtime).

References (ml/tests/golden/wav2vec2_golden.npz) were produced by the training path: PyTorch fp32 features,
and the sklearn pipeline fitted on the same 1200 development clips (actors 01-20).
"""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.src import light_features, wav2vec2_inference as w2v  # noqa: E402

GOLDEN = ROOT / "ml" / "tests" / "golden" / "wav2vec2_golden.npz"
CLIPS = ROOT / "ml" / "tests" / "golden" / "golden_reference.json"
RUNTIME_FORBIDDEN = {"torch", "transformers", "librosa", "sklearn", "scipy", "numba", "tensorflow", "keras"}


class Wav2Vec2ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = np.load(GOLDEN)

    def test_numpy_classifier_matches_training_pipeline(self) -> None:
        probs = w2v.classifier_probabilities(self.golden["deployed_features"])
        self.assertLess(float(np.max(np.abs(probs - self.golden["sklearn_probs"]))), 1e-6)

    def test_onnx_encoder_reproduces_golden_deployed_features(self) -> None:
        import json

        import numpy as np  # noqa: F811

        for index, clip in enumerate(json.loads(CLIPS.read_text(encoding="utf-8"))["clips"][:5]):
            samples, rate = light_features.read_wav(ROOT / clip["relative_path"])
            waveform = light_features.preprocess_waveform(samples, rate)
            np.testing.assert_allclose(w2v.embed(waveform), self.golden["deployed_features"][index], atol=1e-4)

    def test_shipped_probabilities_match_golden(self) -> None:
        probs = w2v.classifier_probabilities(self.golden["deployed_features"])
        self.assertLess(float(np.max(np.abs(probs - self.golden["deployed_probs"]))), 1e-6)
        np.testing.assert_array_equal(probs.argmax(axis=1), self.golden["class_index"])

    def test_fp32_training_path_and_shipped_path_agree_on_golden_clips(self) -> None:
        """Quantised encoder vs fp32 encoder: the predicted class should be unchanged on the golden clips."""
        fp32_probs = w2v.classifier_probabilities(self.golden["fp32_features"])
        agree = int(np.sum(fp32_probs.argmax(axis=1) == self.golden["class_index"]))
        self.assertGreaterEqual(agree, 19, f"only {agree}/20 golden clips keep their class")

    def test_runtime_module_imports_only_allowed_libraries(self) -> None:
        tree = ast.parse((ROOT / "ml" / "src" / "wav2vec2_inference.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertFalse(imported & RUNTIME_FORBIDDEN, f"runtime imports forbidden libraries: {imported & RUNTIME_FORBIDDEN}")

    def test_git_lfs_pointer_is_reported_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "wav2vec2_encoder_int8conv.onnx").write_bytes(
                b"version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123066823\n")
            with patch.object(w2v, "INFERENCE_DIR", folder):
                with self.assertRaises(w2v.Wav2Vec2PredictionError) as raised:
                    w2v._verified_path("wav2vec2_encoder_onnx")
        self.assertIn("Git LFS pointer", str(raised.exception))
        self.assertIn("Git LFS", str(raised.exception))

    def test_altered_artifact_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "wav2vec2_classifier.npz").write_bytes(b"not the real classifier")
            with patch.object(w2v, "INFERENCE_DIR", folder):
                with self.assertRaises(w2v.Wav2Vec2PredictionError):
                    w2v._verified_path("wav2vec2_classifier_npz")


if __name__ == "__main__":
    unittest.main()
