"""Parity and safety tests for the Wav2Vec2 inference path (no torch, transformers, librosa or sklearn at runtime).

References: ml/tests/golden/wav2vec2_golden_5class.npz (5-class, active) and wav2vec2_golden.npz (8-class, kept for the
SER_LABEL_SET=8 fallback). Training-path references come from sklearn pipelines fitted on the development data, and
fp32 features come from PyTorch.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.src import light_features, wav2vec2_inference as w2v  # noqa: E402

GOLDEN_DIR = ROOT / "ml" / "tests" / "golden"
CLIPS = GOLDEN_DIR / "golden_reference.json"
RUNTIME_FORBIDDEN = {"torch", "transformers", "librosa", "sklearn", "scipy", "numba", "tensorflow", "keras"}
SETS = {"5": GOLDEN_DIR / "wav2vec2_golden_5class.npz", "8": GOLDEN_DIR / "wav2vec2_golden.npz"}


class Wav2Vec2ParityTests(unittest.TestCase):
    def test_numpy_classifier_matches_training_pipeline_for_both_label_sets(self) -> None:
        for label_set, path in SETS.items():
            with self.subTest(label_set=label_set):
                golden = np.load(path)
                probs = w2v.classifier_probabilities(golden["deployed_features"], label_set)
                self.assertLess(float(np.max(np.abs(probs - golden["sklearn_probs"]))), 1e-6)

    def test_onnx_encoder_reproduces_golden_deployed_features(self) -> None:
        golden = np.load(SETS["5"])
        clips = json.loads(CLIPS.read_text(encoding="utf-8"))["clips"]
        for index, clip in enumerate(clips[:5]):
            samples, rate = light_features.read_wav(ROOT / clip["relative_path"])
            waveform = light_features.preprocess_waveform(samples, rate)
            np.testing.assert_allclose(w2v.embed(waveform), golden["deployed_features"][index], atol=1e-4)

    def test_shipped_probabilities_match_golden_for_both_label_sets(self) -> None:
        for label_set, path in SETS.items():
            with self.subTest(label_set=label_set):
                golden = np.load(path)
                probs = w2v.classifier_probabilities(golden["deployed_features"], label_set)
                self.assertLess(float(np.max(np.abs(probs - golden["deployed_probs"]))), 1e-6)
                np.testing.assert_array_equal(probs.argmax(axis=1), golden["class_index"])

    def test_predict_path_matches_golden_clip_for_5_class(self) -> None:
        golden = np.load(SETS["5"])
        clips = json.loads(CLIPS.read_text(encoding="utf-8"))["clips"]
        for index in (0, 7):
            samples, rate = light_features.read_wav(ROOT / clips[index]["relative_path"])
            result = w2v.predict_samples(samples, rate, "5")
            self.assertEqual(result["class_index"], int(golden["class_index"][index]))
            probs = np.array([result["probabilities"][c] for c in w2v.LABEL_SETS["5"]])
            self.assertLess(float(np.max(np.abs(probs - golden["deployed_probs"][index]))), 1e-4)

    def test_quantised_encoder_keeps_most_golden_classes(self) -> None:
        """int8-conv encoder against fp32 features: the same class on 17 of the 20 golden clips (measured, 5-class)."""
        golden = np.load(SETS["5"])
        fp32_probs = w2v.classifier_probabilities(golden["fp32_features"], "5")
        agree = int(np.sum(fp32_probs.argmax(axis=1) == golden["class_index"]))
        self.assertGreaterEqual(agree, 17, f"only {agree}/20 golden clips keep their class")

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

    def test_altered_artifact_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "wav2vec2_classifier_5class.npz").write_bytes(b"not the real classifier")
            with patch.object(w2v, "INFERENCE_DIR", folder):
                with self.assertRaises(w2v.Wav2Vec2PredictionError):
                    w2v._verified_path("wav2vec2_classifier_5class_npz")

    def test_unknown_label_set_is_refused(self) -> None:
        with patch.dict("os.environ", {"SER_LABEL_SET": "7"}):
            with self.assertRaises(w2v.Wav2Vec2PredictionError):
                w2v.selected_label_set()


if __name__ == "__main__":
    unittest.main()
