"""Feasibility: embed the 5-class development clips with the HuBERT int8-conv graph, for the same CV folds.

Clips are the same as ml/data/processed/improve/dev_layers5.npz (RAVDESS 01-20 + CREMA-D dev speakers, 5-class).
The order follows the same source files, and the output keeps each clip's speaker so the stored folds apply.
Usage: python ml/experiments/improve/embed_hubert_dev.py --shard 0 --of 2 --threads 4
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from ml.src import light_features  # noqa: E402

ROOT = HERE.parents[2]
PROCESSED = ROOT / "ml" / "data" / "processed"
GRAPH = ROOT / "ml" / "models" / "improve" / "hubert_layer_means_int8conv.onnx"
CLASSES = ("neutral", "happy", "sad", "angry", "surprised")
ORDER8 = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")


def clip_list() -> list[tuple[str, str]]:
    """(path, speaker-key) for every 5-class development clip, in the dev_layers5 order."""
    items = []
    r = np.load(PROCESSED / "retrain" / "embeddings" / "development_int8_conv_fp32_0of1.npz")
    files = r["paths"]
    for i, label in enumerate(r["labels"]):
        name = ORDER8[label]
        name = "neutral" if name == "calm" else name
        if name in CLASSES:
            items.append((str(ROOT / files[i]), f"R{int(r['actors'][i]):02d}"))
    for path in sorted(glob.glob(str(PROCESSED / "more_data" / "cremad_*of*.npz"))):
        d = np.load(path)
        files = d["filename"]
        for i in np.flatnonzero(d["split"] == "dev"):
            name = d["emotion"][i]
            name = "neutral" if name == "calm" else name
            if name in CLASSES:
                items.append((str(ROOT / "ml" / "data" / "external" / "crema-d-repo" / "AudioWAV" / files[i]), "C" + str(d["speaker"][i])))
    return items


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def main() -> None:
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    items = clip_list()
    chunk = np.array_split(np.arange(len(items)), args.of)[args.shard]
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(GRAPH), sess_options=options, providers=["CPUExecutionProvider"])
    X = np.zeros((len(chunk), 13, 768), dtype=np.float32)
    for pos, index in enumerate(chunk):
        path, _ = items[index]
        samples, rate = light_features.read_wav(path)
        waveform = light_features.preprocess_waveform(samples, rate)
        X[pos] = session.run(None, {"input_values": normalise(waveform)[None, :]})[0][:, 0, :]
        if pos % 500 == 0:
            print(f"shard {args.shard}: {pos}/{len(chunk)}", flush=True)
    out = PROCESSED / "improve" / f"hubert_dev5_{args.shard}of{args.of}.npz"
    np.savez(out, X=X, speaker=np.array([items[i][1] for i in chunk]), index=chunk)
    print(f"saved {out.name}", flush=True)


if __name__ == "__main__":
    main()
