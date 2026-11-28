"""Precompute the Log-Mel filterbank and STFT window used by inference.

This is the only place librosa is used for the inference feature path. It
writes ml/artifacts/inference/logmel_filterbank.npz, which the TensorFlow-free
numpy feature code loads at runtime, and records its SHA-256 in manifest.json.

Run from the project root (training environment):
    .venv\\Scripts\\python.exe ml\\src\\build_logmel_filterbank.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "inference"
OUTPUT = ARTIFACT_DIR / "logmel_filterbank.npz"
MANIFEST = ARTIFACT_DIR / "manifest.json"
FEATURES = ROOT / "ml" / "config" / "features.json"


def main() -> None:
    config = json.loads(FEATURES.read_text(encoding="utf-8"))
    assert config["window"] == "hann" and config["n_mels"] == 64 and config["power"] == 2.0
    mel_basis = librosa.filters.mel(
        sr=config["sample_rate"],
        n_fft=config["n_fft"],
        n_mels=config["n_mels"],
        fmin=config["fmin"],
        fmax=config["fmax"],
        dtype=np.float32,
    )
    window = librosa.filters.get_window(config["window"], config["win_length"], fftbins=True).astype(np.float64)
    np.savez(OUTPUT, mel_basis=mel_basis, window=window)

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest["artifacts"]["logmel_filterbank"] = {
        "filename": OUTPUT.name,
        "sha256": digest,
        "size_bytes": OUTPUT.stat().st_size,
        "mel_basis_shape": list(mel_basis.shape),
        "window_shape": list(window.shape),
        "built_with": f"librosa {librosa.__version__}",
        "parameters": {k: config[k] for k in ("sample_rate", "n_fft", "win_length", "hop_length", "n_mels", "fmin", "fmax", "power")},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"mel_basis {mel_basis.shape} {mel_basis.dtype}, window {window.shape}, sha256 {digest}")


if __name__ == "__main__":
    main()
