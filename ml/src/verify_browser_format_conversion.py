"""Check that compressed copies of the golden clips keep their predicted class.

The browser converts uploads by decoding them, downmixing to mono and writing
PCM-16 WAV at the source sample rate. The backend then resamples to 16 kHz, as
it does for training data. This script repeats those steps in Python:

  original WAV -> encode to MP3 / Opus / FLAC (libsndfile)
               -> decode -> mean of channels -> PCM-16 WAV at source rate
               -> light_inference.predict_wav (backend resamples to 16 kHz)

and compares each result with the golden prediction for the original WAV.
Only actors 01-20 (the golden set) are used.

Limitations: this uses libsndfile, not the browser's own decoder or resampler,
and ffmpeg was not used. Lossy codecs change the waveform slightly, so small
probability differences are expected. A different class would be a real
change in behaviour.

Finding (measured): an earlier version resampled to 16 kHz in the browser and
then rounded to 16 bits. That rounding alone changed FLAC probabilities by up to
0.047, because the quiet spectral bins are sensitive to it. Writing PCM-16 at the
source rate removes that step: the lossless FLAC copies now match the golden
probabilities to 3e-6. The MP3 and Opus differences come from the lossy codecs.

Run from the project root:
    .venv\\Scripts\\python.exe ml\\src\\verify_browser_format_conversion.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ml.src import light_features, light_inference  # noqa: E402

GOLDEN_DIR = ROOT / "ml" / "tests" / "golden"
FORMATS = (
    ("MP3", "MPEG_LAYER_III", "mp3"),
    ("OGG", "OPUS", "opus"),
    ("FLAC", "PCM_16", "flac"),
)


def browser_style_wav(compressed: Path, destination: Path) -> Path:
    """Decode and downmix, then write PCM-16 WAV at the source sample rate, as the browser does.

    The backend resamples this file to 16 kHz itself, the same way it treats
    the RAVDESS recordings. (The browser only resamples to 16 kHz when the
    source-rate WAV would exceed 4 MiB; that case is not tested here.)
    """
    samples, sample_rate = sf.read(compressed, dtype="float32", always_2d=True)
    mono = np.asarray(samples.mean(axis=1), dtype=np.float32)
    pcm = np.round(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(destination), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return destination


def main() -> None:
    golden = np.load(GOLDEN_DIR / "golden_reference.npz")
    clips = json.loads((GOLDEN_DIR / "golden_reference.json").read_text(encoding="utf-8"))["clips"]
    assert all(int(clip["actor_id"]) <= 20 for clip in clips), "test actors must not be used"

    summary: dict[str, dict[str, object]] = {}
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        for format_name, subtype, extension in FORMATS:
            agree = 0
            differences: list[float] = []
            mismatches: list[str] = []
            for index, clip in enumerate(clips):
                original = ROOT / clip["relative_path"]
                samples, sample_rate = sf.read(original, dtype="float32", always_2d=True)
                compressed = work / f"{index:02d}.{extension}"
                sf.write(compressed, samples, sample_rate, format=format_name, subtype=subtype)
                wav = browser_style_wav(compressed, work / f"{index:02d}_{extension}.wav")
                result = light_inference.predict_wav(wav)
                probs = np.array([result["probabilities"][label] for label in light_inference.EXPECTED_CLASSES])
                if result["class_index"] == int(golden["class_index"][index]):
                    agree += 1
                else:
                    mismatches.append(clip["relative_path"].rsplit("/", 1)[-1])
                differences.append(float(np.max(np.abs(probs - golden["probabilities"][index]))))
            summary[format_name] = {
                "clips": len(clips),
                "same_class": agree,
                "max_probability_difference": round(max(differences), 6),
                "mean_probability_difference": round(float(np.mean(differences)), 6),
                "class_mismatches": mismatches,
            }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
