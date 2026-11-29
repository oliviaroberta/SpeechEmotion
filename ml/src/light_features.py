"""numpy re-implementation of the inference audio path (no librosa, no TensorFlow).

Mirrors, step for step, the librosa calls used by ml/src/audio_preprocessing.py
and ml/src/audio_features.py for inference:

  1. stereo -> mono (arithmetic mean)                  (unchanged numpy)
  2. resample to 16 kHz with soxr 'soxr_hq'            librosa.resample
  3. silence trim: RMS frames, dB vs max, top_db=40     librosa.effects.trim
  4. crop (max-energy window) or symmetric zero-pad to 56,000 samples
  5. STFT: n_fft=1024, hop=256, periodic Hann, centred zero padding
  6. power spectrogram -> Slaney mel filterbank (precomputed artifact)
  7. power_to_db(ref=1.0, amin=1e-10, top_db=80)
  8. per-band normalisation with training-only mean/std (normalization.npz)

Librosa is only used to build the mel filterbank artifact
(ml/src/build_logmel_filterbank.py); this module loads that artifact.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "inference"
FILTERBANK_PATH = ARTIFACT_DIR / "logmel_filterbank.npz"
NORMALIZATION_PATH = ARTIFACT_DIR / "normalization.npz"
PREPROCESSING_CONFIG = ROOT / "ml" / "config" / "preprocessing.json"
FEATURE_CONFIG = ROOT / "ml" / "config" / "features.json"

TARGET_SAMPLE_RATE = 16000
TARGET_LENGTH = 56000
SILENCE_TOP_DB = 40.0
TRIM_FRAME_LENGTH = 2048
TRIM_HOP_LENGTH = 512
N_FFT = 1024
HOP_LENGTH = 256
POWER_TO_DB_REF = 1.0
POWER_TO_DB_AMIN = 1e-10
POWER_TO_DB_TOP_DB = 80.0
EXPECTED_MEL_BANDS = 64

_lock = threading.Lock()
_filterbank: tuple[np.ndarray, np.ndarray] | None = None
_normalization: tuple[np.ndarray, np.ndarray] | None = None


class FeatureInputError(ValueError):
    """The recording cannot be processed as valid audio."""


class FeatureArtifactError(RuntimeError):
    """A required inference artifact (filterbank or normalization) is missing or invalid."""


def _load_filterbank() -> tuple[np.ndarray, np.ndarray]:
    global _filterbank
    with _lock:
        if _filterbank is None:
            check_configs()
            try:
                with np.load(FILTERBANK_PATH) as data:
                    mel_basis = np.asarray(data["mel_basis"], dtype=np.float32)
                    window = np.asarray(data["window"], dtype=np.float64)
            except (OSError, KeyError, ValueError) as error:
                raise FeatureArtifactError(f"Log-Mel filterbank artifact is missing or unreadable: {FILTERBANK_PATH}") from error
            if mel_basis.shape != (EXPECTED_MEL_BANDS, N_FFT // 2 + 1) or window.shape != (N_FFT,):
                raise FeatureArtifactError("Log-Mel filterbank artifact has an unexpected shape.")
            _filterbank = (mel_basis, window)
    return _filterbank


def _load_normalization() -> tuple[np.ndarray, np.ndarray]:
    global _normalization
    with _lock:
        if _normalization is None:
            try:
                with np.load(NORMALIZATION_PATH) as data:
                    mean = np.asarray(data["mean"], dtype=np.float32)
                    std = np.asarray(data["std"], dtype=np.float32)
            except (OSError, KeyError, ValueError) as error:
                raise FeatureArtifactError(f"Normalization artifact is missing or unreadable: {NORMALIZATION_PATH}") from error
            if mean.shape != (EXPECTED_MEL_BANDS,) or std.shape != (EXPECTED_MEL_BANDS,) or np.any(std <= 0):
                raise FeatureArtifactError("Normalization statistics do not match the frozen CNN contract.")
            _normalization = (mean, std)
    return _normalization


def check_configs() -> None:
    """Fail fast if the frozen preprocessing/feature configuration has drifted."""
    pre = json.loads(PREPROCESSING_CONFIG.read_text(encoding="utf-8"))
    feat = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    expected_pre = {
        "target_sample_rate": TARGET_SAMPLE_RATE,
        "target_length_samples": TARGET_LENGTH,
        "silence_top_db": 40,
        "frame_length": TRIM_FRAME_LENGTH,
        "trim_hop_length": TRIM_HOP_LENGTH,
        "resample_method": "soxr_hq",
    }
    expected_feat = {"sample_rate": TARGET_SAMPLE_RATE, "n_fft": N_FFT, "hop_length": HOP_LENGTH, "n_mels": EXPECTED_MEL_BANDS, "window": "hann", "power": 2.0, "power_to_db_ref": 1.0, "amin": 1e-10, "top_db": 80}
    for key, value in expected_pre.items():
        if pre.get(key) != value:
            raise RuntimeError(f"preprocessing.json {key} is {pre.get(key)!r}, expected {value!r}")
    for key, value in expected_feat.items():
        if feat.get(key) != value:
            raise RuntimeError(f"features.json {key} is {feat.get(key)!r}, expected {value!r}")


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a PCM_16 WAV as float32 with shape (samples, channels)."""
    info = sf.info(path)
    if info.format != "WAV" or info.subtype != "PCM_16" or info.samplerate <= 0:
        raise FeatureInputError(f"Unsupported audio file: {path}")
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return samples, int(sample_rate)


def to_mono(samples: np.ndarray) -> tuple[np.ndarray, int]:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        return x, 1
    if x.ndim == 2 and x.shape[1] in (1, 2):
        mono = x[:, 0] if x.shape[1] == 1 else x.mean(axis=1, dtype=np.float32)
        return np.asarray(mono, dtype=np.float32), x.shape[1]
    raise FeatureInputError("Audio must have mono or stereo channel dimensions")


def resample_soxr_hq(y: np.ndarray, orig_sr: int) -> np.ndarray:
    """Match librosa.resample(res_type='soxr_hq'): soxr, then fix_length, then float32."""
    if orig_sr == TARGET_SAMPLE_RATE:
        return y
    ratio = float(TARGET_SAMPLE_RATE) / orig_sr
    n_samples = int(math.ceil(y.shape[0] * ratio))
    resampled = soxr.resample(y, orig_sr, TARGET_SAMPLE_RATE, quality="soxr_hq")
    if resampled.shape[0] >= n_samples:
        resampled = resampled[:n_samples]
    else:
        resampled = np.pad(resampled, (0, n_samples - resampled.shape[0]))
    return np.asarray(resampled, dtype=np.float32)


def _rms_frames(y: np.ndarray) -> np.ndarray:
    """librosa.feature.rms defaults: center=True, constant zero padding, float32."""
    pad = TRIM_FRAME_LENGTH // 2
    padded = np.pad(y, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, TRIM_FRAME_LENGTH)[::TRIM_HOP_LENGTH]
    power = np.mean(np.square(frames, dtype=np.float32), axis=-1, dtype=np.float32)
    return np.sqrt(power, dtype=np.float32)


def trim_silence(y: np.ndarray) -> tuple[np.ndarray, int, int]:
    """librosa.effects.trim(y, top_db=40, frame_length=2048, hop_length=512)."""
    mse = _rms_frames(y)
    magnitude = np.abs(mse)
    ref_value = np.max(magnitude)
    power = np.square(magnitude)
    amin = np.float32(1e-5) ** 2
    db = 10.0 * np.log10(np.maximum(amin, power)) - 10.0 * np.log10(np.maximum(amin, ref_value**2))
    non_silent = db > -SILENCE_TOP_DB
    nonzero = np.flatnonzero(non_silent)
    if nonzero.size == 0:
        return y[0:0], 0, 0
    start = int(nonzero[0]) * TRIM_HOP_LENGTH
    end = min(y.shape[0], (int(nonzero[-1]) + 1) * TRIM_HOP_LENGTH)
    return y[start:end], start, end


def fit_to_target_length(trimmed: np.ndarray) -> np.ndarray:
    """Max-energy crop (earliest tie) or symmetric odd-sample zero padding, as in audio_preprocessing."""
    target = TARGET_LENGTH
    if len(trimmed) > target:
        energy = np.concatenate(([0.0], np.cumsum(np.square(trimmed, dtype=np.float64))))
        starts = np.arange(len(trimmed) - target + 1)
        window_energy = energy[starts + target] - energy[starts]
        maximum = window_energy.max()
        crop_start = int(np.flatnonzero(np.isclose(window_energy, maximum, rtol=1e-12, atol=1e-12))[0])
        final = trimmed[crop_start : crop_start + target]
    elif len(trimmed) < target:
        missing = target - len(trimmed)
        pad_before = missing // 2
        final = np.pad(trimmed, (pad_before, missing - pad_before))
    else:
        final = trimmed
    return np.ascontiguousarray(final, dtype=np.float32)


def preprocess_waveform(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return the final 56,000-sample float32 waveform for one recording."""
    if sample_rate <= 0:
        raise FeatureInputError("Audio must have a positive sample rate")
    x = np.asarray(samples)
    if x.size == 0 or not np.isfinite(x).all():
        raise FeatureInputError("Audio must be non-empty and finite")
    mono, _ = to_mono(x)
    y = resample_soxr_hq(mono, int(sample_rate))
    if y.size == 0 or not np.isfinite(y).all():
        raise FeatureInputError("No meaningful finite signal remains after resampling")
    trimmed, _, _ = trim_silence(y)
    if trimmed.size == 0 or not np.isfinite(trimmed).all():
        raise FeatureInputError("No meaningful finite signal remains after trimming")
    final = fit_to_target_length(trimmed)
    if final.shape != (TARGET_LENGTH,) or not np.isfinite(final).all():
        raise FeatureInputError("Invalid final waveform")
    return final


def log_mel_spectrogram(waveform: np.ndarray) -> np.ndarray:
    """librosa.feature.melspectrogram(center=True, pad_mode='constant') + power_to_db, in numpy."""
    mel_basis, window = _load_filterbank()
    pad = N_FFT // 2
    padded = np.pad(waveform, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]  # (time, n_fft)
    spectrum = np.fft.rfft(frames.astype(np.float64) * window, axis=1).astype(np.complex64)  # (time, bins)
    power = np.abs(spectrum.T) ** 2.0  # (bins, time), float32
    mel = np.einsum("...ft,mf->...mt", power, mel_basis, optimize=True).astype(np.float32)
    log_mel = 10.0 * np.log10(np.maximum(POWER_TO_DB_AMIN, mel))
    log_mel -= 10.0 * np.log10(np.maximum(POWER_TO_DB_AMIN, POWER_TO_DB_REF))
    log_mel = np.maximum(log_mel, log_mel.max() - POWER_TO_DB_TOP_DB)
    return np.ascontiguousarray(log_mel, dtype=np.float32)


def model_features_from_waveform(waveform: np.ndarray) -> np.ndarray:
    """Log-Mel -> training normalisation -> CNN input shaped (1, 64, 219, 1)."""
    mean, std = _load_normalization()
    log_mel = log_mel_spectrogram(waveform)
    normalized = np.ascontiguousarray((log_mel - mean[:, None]) / std[:, None], dtype=np.float32)
    if normalized.shape != (EXPECTED_MEL_BANDS, 219) or not np.isfinite(normalized).all():
        raise RuntimeError("Normalized feature has an invalid shape or non-finite values.")
    return normalized[None, :, :, None]


def features_from_wav(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (waveform, model_input) for one WAV file."""
    samples, sample_rate = read_wav(path)
    waveform = preprocess_waveform(samples, sample_rate)
    return waveform, model_features_from_waveform(waveform)


def trimmed_mono_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono, 16 kHz, with leading and trailing silence trimmed, not yet fitted to 3.5 s."""
    x = np.asarray(samples)
    if sample_rate <= 0 or x.size == 0 or not np.isfinite(x).all():
        raise FeatureInputError("Audio must be non-empty, finite, and have a positive sample rate")
    mono, _ = to_mono(x)
    y = resample_soxr_hq(mono, int(sample_rate))
    trimmed, _, _ = trim_silence(y)
    if trimmed.size == 0 or not np.isfinite(trimmed).all():
        raise FeatureInputError("No meaningful finite signal remains after trimming")
    return np.ascontiguousarray(trimmed, dtype=np.float32)


WINDOW_SAMPLES = TARGET_LENGTH
WINDOW_HOP_SAMPLES = TARGET_LENGTH // 2


def inference_windows(trimmed: np.ndarray) -> list[np.ndarray]:
    """One 3.5 s window if the speech fits (identical to preprocess_waveform), otherwise 50%-overlapping windows.

    The last window is aligned to the end of the speech, so the whole utterance is covered.
    """
    if trimmed.shape[0] <= WINDOW_SAMPLES:
        return [fit_to_target_length(trimmed)]
    starts = list(range(0, trimmed.shape[0] - WINDOW_SAMPLES + 1, WINDOW_HOP_SAMPLES))
    last = trimmed.shape[0] - WINDOW_SAMPLES
    if starts[-1] != last:
        starts.append(last)
    return [np.ascontiguousarray(trimmed[s:s + WINDOW_SAMPLES], dtype=np.float32) for s in starts]
