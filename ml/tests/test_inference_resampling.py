"""Inference preprocessing on synthetic 44.1 kHz and 48 kHz WAV files.

Checks the output shapes (56,000-sample waveform, 64x219 Log-Mel model input)
and that resampling keeps a 1 kHz tone at the same frequency and amplitude.
When librosa is installed, the numpy resampler is also compared with librosa's
soxr_hq output, which is what the training pipeline used.
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ml.src import light_features

TONE_HZ = 1000.0
AMPLITUDE = 0.5
DURATION_SECONDS = 1.5


def _tone(sample_rate: int) -> np.ndarray:
    t = np.arange(int(DURATION_SECONDS * sample_rate)) / sample_rate
    return (AMPLITUDE * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)


def _dominant_frequency(signal: np.ndarray, sample_rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(signal.size)))
    return float(np.argmax(spectrum)) * sample_rate / signal.size


class ResamplingInferenceTests(unittest.TestCase):
    def _write_wav(self, sample_rate: int, directory: Path) -> Path:
        path = directory / f"tone_{sample_rate}.wav"
        sf.write(path, _tone(sample_rate), sample_rate, subtype="PCM_16")
        return path

    def test_44k1_and_48k_wavs_produce_expected_model_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for rate in (44100, 48000):
                with self.subTest(sample_rate=rate):
                    path = self._write_wav(rate, Path(directory))
                    waveform, model_input = light_features.features_from_wav(path)
                    self.assertEqual(waveform.shape, (light_features.TARGET_LENGTH,))
                    self.assertEqual(waveform.dtype, np.float32)
                    self.assertEqual(model_input.shape, (1, 64, 219, 1))
                    self.assertTrue(np.isfinite(model_input).all())

    def test_resampled_tone_keeps_frequency_and_amplitude(self) -> None:
        for rate in (44100, 48000):
            with self.subTest(sample_rate=rate):
                resampled = light_features.resample_soxr_hq(_tone(rate), rate)
                self.assertEqual(resampled.shape[0], math.ceil(_tone(rate).shape[0] * 16000 / rate))
                frequency = _dominant_frequency(resampled, 16000)
                self.assertLess(abs(frequency - TONE_HZ), 5.0)
                self.assertAlmostEqual(float(np.max(np.abs(resampled))), AMPLITUDE, delta=0.02)

    def test_16k_input_is_not_resampled(self) -> None:
        signal = _tone(16000)
        np.testing.assert_array_equal(light_features.resample_soxr_hq(signal, 16000), signal)

    def test_resampler_matches_librosa_soxr_hq(self) -> None:
        librosa = optional_import("librosa")
        for rate in (44100, 48000):
            with self.subTest(sample_rate=rate):
                signal = _tone(rate)
                expected = librosa.resample(signal, orig_sr=rate, target_sr=16000, res_type="soxr_hq")
                actual = light_features.resample_soxr_hq(signal, rate)
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(float(np.max(np.abs(actual - expected))), 1e-6)


def optional_import(name: str):
    """Import an optional module or skip the test, without requiring pytest at import time."""
    try:
        return __import__(name)
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise unittest.SkipTest(f"{name} is not installed: {error}") from error


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
