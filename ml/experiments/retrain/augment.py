"""Waveform augmentation for training clips (16 kHz, 56,000 samples).

Every function takes a seeded numpy Generator, so augmented copies are
reproducible. The parameters are fixed ranges and are not fitted to any data.
Background noise is synthetic (coloured noise and mains-style hum), because the
project has no noise corpus; this is a known limitation.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from ml.src.light_features import TARGET_LENGTH, TARGET_SAMPLE_RATE, fit_to_target_length

SR = TARGET_SAMPLE_RATE


def random_gain(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (y * 10 ** (rng.uniform(-6, 6) / 20)).astype(np.float32)


def _coloured_noise(length: int, exponent: float, rng: np.random.Generator) -> np.ndarray:
    """Noise with power spectral density proportional to 1/f^exponent (0 white, 1 pink, 2 brown)."""
    white = rng.standard_normal(length)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / SR)
    freqs[0] = freqs[1]
    spectrum *= freqs ** (-exponent / 2.0)
    noise = np.fft.irfft(spectrum, n=length)
    return (noise / (np.std(noise) + 1e-12)).astype(np.float32)


def background_noise(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["white", "pink", "brown", "hum"])
    if kind == "hum":
        t = np.arange(TARGET_LENGTH) / SR
        base = rng.choice([50.0, 60.0])
        noise = sum(np.sin(2 * np.pi * base * k * t + rng.uniform(0, 2 * np.pi)) / k for k in (1, 2, 3))
        noise = noise + 0.3 * _coloured_noise(TARGET_LENGTH, 1.0, rng)
        noise = (noise / (np.std(noise) + 1e-12)).astype(np.float32)
    else:
        exponent = {"white": 0.0, "pink": 1.0, "brown": 2.0}[str(kind)]
        noise = _coloured_noise(TARGET_LENGTH, exponent, rng)
    snr_db = rng.uniform(5, 30)
    speech_power = np.mean(np.square(y[y != 0])) if np.any(y != 0) else 1e-8
    noise_scale = np.sqrt(speech_power / (10 ** (snr_db / 10)))
    return (y + noise_scale * noise).astype(np.float32)


def band_limit(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Imitate a laptop microphone: high-pass near 80 Hz and low-pass between 3.5 and 7 kHz."""
    cutoff = rng.uniform(3500, 7000)
    high = signal.butter(2, 80.0, btype="highpass", fs=SR, output="sos")
    low = signal.butter(4, cutoff, btype="lowpass", fs=SR, output="sos")
    return signal.sosfilt(low, signal.sosfilt(high, y)).astype(np.float32)


def reverb(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Convolve with a synthetic room impulse response (exponentially decaying noise)."""
    t60 = rng.uniform(0.2, 0.6)
    length = int(0.6 * SR)
    t = np.arange(length) / SR
    rir = rng.standard_normal(length) * np.exp(-6.9 * t / t60)
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir ** 2)) + 1e-12
    wet = signal.fftconvolve(y, rir)[:TARGET_LENGTH]
    mix = rng.uniform(0.2, 0.4)
    scale = np.sqrt(np.sum(y ** 2) / (np.sum(wet ** 2) + 1e-12))
    return ((1 - mix) * y + mix * wet * scale).astype(np.float32)


def time_shift(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shift by up to 20% of the clip, filling with silence (no wrap-around)."""
    shift = int(rng.uniform(-0.2, 0.2) * TARGET_LENGTH)
    out = np.zeros_like(y)
    if shift >= 0:
        out[shift:] = y[: TARGET_LENGTH - shift]
    else:
        out[: TARGET_LENGTH + shift] = y[-shift:]
    return out


def pitch_shift(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    import librosa

    steps = rng.uniform(-2.0, 2.0)
    shifted = librosa.effects.pitch_shift(y, sr=SR, n_steps=steps)
    return fit_to_target_length(shifted)


def time_stretch(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    import librosa

    rate = rng.uniform(0.9, 1.1)
    stretched = librosa.effects.time_stretch(y, rate=rate)
    return fit_to_target_length(stretched)


OPERATIONS = {
    "band_limit": (band_limit, 0.5),
    "background_noise": (background_noise, 0.6),
    "reverb": (reverb, 0.3),
    "time_shift": (time_shift, 0.5),
    "pitch_shift": (pitch_shift, 0.4),
    "time_stretch": (time_stretch, 0.4),
}


def augment(y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """Gain is always applied. Each other operation is applied with its own probability."""
    applied = ["random_gain"]
    out = random_gain(y, rng)
    for name, (function, probability) in OPERATIONS.items():
        if rng.uniform() < probability:
            out = function(out, rng).astype(np.float32)
            applied.append(name)
    out = fit_to_target_length(out)
    if not np.isfinite(out).all():
        raise ValueError("augmentation produced non-finite samples")
    return out, applied
