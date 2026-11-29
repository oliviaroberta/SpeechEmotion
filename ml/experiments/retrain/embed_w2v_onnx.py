"""Compute per-layer time-means with a Wav2Vec2 ONNX graph (fp32 or int8), sharded for parallel runs.

Input: deployed preprocessing (light_features) -> numpy zero-mean/unit-variance normalisation.
Output: layer_means with shape (clips, 13, 768) in each shard file.

Usage (project root):
    python ml/experiments/retrain/embed_w2v_onnx.py --graph int8 --split development --shard 0 --of 2 --threads 4
    python ml/experiments/retrain/embed_w2v_onnx.py --graph int8 --split test --shard 0 --of 1 --threads 8

--split development: actors 01-20 (training + CV). --split test: actors 21-24; only run it for the final evaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from common import PROCESSED, ROOT, CLASS_ORDER  # noqa: E402

from ml.src import light_features  # noqa: E402

MODELS = ROOT / "ml" / "models" / "retrain"
TEST_ACTORS = (21, 22, 23, 24)


def normalise_numpy(waveform: np.ndarray) -> np.ndarray:
    x = np.asarray(waveform, dtype=np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def rows_for(split: str) -> list[dict[str, str]]:
    import csv

    from common import MANIFEST

    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if split == "development":
        selected = [r for r in rows if 1 <= int(r["actor_id"]) <= 20]
    elif split == "test":
        selected = [r for r in rows if int(r["actor_id"]) in TEST_ACTORS]
    else:
        raise ValueError(split)
    return sorted(selected, key=lambda r: r["relative_path"])


def main() -> None:
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", choices=["fp32", "int8", "int8_conv_fp32", "fp16"], default="fp32")
    parser.add_argument("--split", choices=["development", "test"], default="development")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    rows = rows_for(args.split)
    chunk = np.array_split(np.arange(len(rows)), args.of)[args.shard]
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    graph_path = MODELS / f"w2v_layer_means_{args.graph}.onnx" if args.graph in ("fp32", "int8") else MODELS / "variants" / ("int8_conv_fp32.onnx" if args.graph == "int8_conv_fp32" else "fp16.onnx")
    session = ort.InferenceSession(str(graph_path), sess_options=options, providers=["CPUExecutionProvider"])

    layer_means = np.zeros((len(chunk), 13, 768), dtype=np.float32)
    for position, index in enumerate(chunk):
        row = rows[index]
        samples, rate = light_features.read_wav(ROOT / row["relative_path"])
        waveform = light_features.preprocess_waveform(samples, rate)
        out = session.run(None, {"input_values": normalise_numpy(waveform)[None, :]})[0]  # (13, 1, 768)
        layer_means[position] = out[:, 0, :]
        if position % 100 == 0:
            print(f"{args.split} shard {args.shard}: {position}/{len(chunk)}", flush=True)

    out_dir = PROCESSED / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = np.array([CLASS_ORDER.index(rows[i]["emotion"]) for i in chunk])
    actors = np.array([int(rows[i]["actor_id"]) for i in chunk])
    paths = np.array([rows[i]["relative_path"].replace("\\", "/") for i in chunk])
    target = out_dir / f"{args.split}_{args.graph}_{args.shard}of{args.of}.npz"
    np.savez(target, layer_means=layer_means, labels=labels, actors=actors, paths=paths)
    print(f"saved {target.name} ({len(chunk)} clips)", flush=True)


if __name__ == "__main__":
    main()
