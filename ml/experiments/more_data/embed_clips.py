"""Embed clips from the combined manifest with the shipped int8-conv Wav2Vec2 encoder (frozen).

Same preprocessing and pooling as the shipped model: light_features.preprocess_waveform (trim, 3.5 s fit),
numpy zero-mean/unit-variance normalisation, ONNX encoder, per-layer time-means (13 x 768). The saved
array keeps all layers so either pooling can be evaluated; the shipped pooling is the average over layers.

Usage (project root):
    python ml/experiments/more_data/embed_clips.py --corpus cremad --shard 0 --of 2 --threads 4
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from ml.src import light_features  # noqa: E402


def normalise_numpy(waveform: np.ndarray) -> np.ndarray:
    """Wav2Vec2 feature-extractor normalisation (zero mean, unit variance per clip)."""
    x = np.asarray(waveform, dtype=np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)

ROOT = HERE.parents[2]
MANIFEST = ROOT / "ml" / "metadata" / "more_data" / "clips.csv"
EXTERNAL = ROOT / "ml" / "data" / "external"
OUT = ROOT / "ml" / "data" / "processed" / "more_data"
ENCODER = ROOT / "ml" / "artifacts" / "inference" / "wav2vec2_encoder_int8conv.onnx"


def clip_path(row: dict[str, str]) -> Path:
    if row["corpus"] == "cremad":
        return EXTERNAL / "crema-d-repo" / "AudioWAV" / row["file"]
    return ROOT / row["file"]


def main() -> None:
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["ravdess", "cremad", "esd"], required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["corpus"] == args.corpus]
    rows = sorted(rows, key=lambda r: r["file"])
    chunk = np.array_split(np.arange(len(rows)), args.of)[args.shard]

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(ENCODER), sess_options=options, providers=["CPUExecutionProvider"])
    means = np.zeros((len(chunk), 13, 768), dtype=np.float32)
    kept = []
    for position, index in enumerate(chunk):
        row = rows[index]
        samples, rate = light_features.read_wav(clip_path(row))
        waveform = light_features.preprocess_waveform(samples, rate)
        out = session.run(None, {"input_values": normalise_numpy(waveform)[None, :]})[0]
        means[position] = out[:, 0, :]
        kept.append(index)
        if position % 200 == 0:
            print(f"{args.corpus} shard {args.shard}: {position}/{len(chunk)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{args.corpus}_{args.shard}of{args.of}.npz"
    np.savez(
        target,
        layer_means=means,
        speaker=np.array([rows[i]["speaker"] for i in chunk]),
        filename=np.array([rows[i]["file"] for i in chunk]),
        emotion=np.array([rows[i]["emotion"] for i in chunk]),
        split=np.array([rows[i]["split"] for i in chunk]),
        label_5=np.array([rows[i]["label_5"] for i in chunk]),
        label_6=np.array([rows[i]["label_6"] for i in chunk]),
    )
    print(f"saved {target.name} ({len(chunk)} clips)", flush=True)


if __name__ == "__main__":
    main()
