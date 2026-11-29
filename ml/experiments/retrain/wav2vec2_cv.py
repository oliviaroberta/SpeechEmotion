"""Phase 3: frozen Wav2Vec2-base embeddings with a small classifier, same CV folds (actors 01-20 only).

Steps:
  1. Extract hidden states for every development clip (deployed preprocessing,
     3.5 s, Wav2Vec2 feature-extractor normalisation). Cached in ml/data/processed/retrain.
  2. For three pooling variants, fit a standard-scaled logistic regression on the
     training actors of each outer fold and score the test actors.
  3. Measure: ONNX int8 size of the encoder, CPU time per clip, and the Vercel bundle estimate.

Run from the project root (after the CNN run finishes, to avoid CPU contention):
    .venv\\Scripts\\python.exe ml\\experiments\\retrain\\wav2vec2_cv.py --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from common import CLASS_ORDER, METADATA, N_FOLDS, PROCESSED, ROOT, confusion, fold_split, load_development_manifest, macro_f1  # noqa: E402

from ml.src import light_features  # noqa: E402

MODEL_ID = "facebook/wav2vec2-base"
CACHE = ROOT / "ml" / ".cache" / "huggingface"
EMBEDDINGS = PROCESSED / "wav2vec2_hidden_states.npz"
ONNX_DIR = METADATA / "wav2vec2_export"  # small metadata only; the model files stay in ml/models (git-ignored)
MODELS = ROOT / "ml" / "models" / "retrain"


def extract() -> None:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    torch.set_num_threads(8)
    rows = load_development_manifest()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID, cache_dir=CACHE, local_files_only=True)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID, cache_dir=CACHE, local_files_only=True).eval()
    n = len(rows)
    layers = model.config.num_hidden_layers + 1  # embedding layer plus 12 transformer layers
    layer_means = np.zeros((n, layers, 768), dtype=np.float32)
    last_std = np.zeros((n, 768), dtype=np.float32)
    started = time.time()
    with torch.inference_mode():
        for start in range(0, n, 8):
            batch_rows = rows[start : start + 8]
            waves = []
            for row in batch_rows:
                samples, rate = light_features.read_wav(ROOT / row["relative_path"])
                waves.append(light_features.preprocess_waveform(samples, rate).astype(np.float32))
            inputs = extractor(waves, sampling_rate=16000, return_tensors="pt", padding=False)
            outputs = model(inputs.input_values, output_hidden_states=True)
            for offset, hidden in enumerate(outputs.hidden_states):
                layer_means[start : start + len(batch_rows), offset] = hidden.mean(dim=1).numpy()
            last = outputs.hidden_states[-1]
            last_std[start : start + len(batch_rows)] = last.std(dim=1, unbiased=False).numpy()
            if start % 200 == 0:
                print(f"embeddings {start}/{n} ({time.time() - started:.0f} s)", flush=True)
    labels = np.array([CLASS_ORDER.index(r["emotion"]) for r in rows])
    actors = np.array([int(r["actor_id"]) for r in rows])
    np.savez(EMBEDDINGS, layer_means=layer_means, last_std=last_std, labels=labels, actors=actors)
    print(f"saved embeddings for {n} clips in {time.time() - started:.0f} s", flush=True)


def variant_features(name: str, data: dict[str, np.ndarray]) -> np.ndarray:
    if name == "last_layer_mean_std":
        return np.concatenate([data["layer_means"][:, -1], data["last_std"]], axis=1)
    if name == "layer_average_mean":
        return data["layer_means"].mean(axis=1)
    if name == "layer6_mean":
        return data["layer_means"][:, 6]
    raise ValueError(name)


def evaluate() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    data = dict(np.load(EMBEDDINGS))
    actors = data["actors"]
    labels = data["labels"]
    summaries = {}
    for variant in ("last_layer_mean_std", "layer_average_mean", "layer6_mean"):
        features = variant_features(variant, data)
        folds = []
        all_idx, all_probs, all_labels = [], [], []
        for fold in range(N_FOLDS):
            split = fold_split(fold)
            train = np.flatnonzero(np.isin(actors, split["train"]) | np.isin(actors, split["validation"]) & False)
            train = np.flatnonzero(np.isin(actors, split["train"]))
            test = np.flatnonzero(np.isin(actors, split["test"]))
            model = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42))])
            model.fit(features[train], labels[train])
            probs = model.predict_proba(features[test])
            pred = probs.argmax(axis=1)
            folds.append({
                "fold": fold,
                "test_actors": list(split["test"]),
                "accuracy": float(np.mean(pred == labels[test])),
                "macro_f1": macro_f1(labels[test], pred),
            })
            all_idx.append(test)
            all_probs.append(probs)
            all_labels.append(labels[test])
        idx = np.concatenate(all_idx)
        probs = np.concatenate(all_probs)
        y = np.concatenate(all_labels)
        pred = probs.argmax(axis=1)
        accuracies = np.array([f["accuracy"] for f in folds])
        macro_f1s = np.array([f["macro_f1"] for f in folds])
        summary = {
            "variant": variant,
            "folds": folds,
            "accuracy_mean": float(accuracies.mean()),
            "accuracy_std": float(accuracies.std(ddof=1)),
            "macro_f1_mean": float(macro_f1s.mean()),
            "macro_f1_std": float(macro_f1s.std(ddof=1)),
            "pooled_confusion_matrix": confusion(y, pred).tolist(),
            "feature_dimension": int(features.shape[1]),
        }
        summaries[variant] = summary
        np.savez(METADATA / "cv_predictions" / f"wav2vec2_{variant}.npz", indices=idx, probabilities=probs, labels=y)
        print(f"{variant}: accuracy {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}, "
              f"macro-F1 {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}", flush=True)
    (METADATA / "cv_wav2vec2.json").write_text(json.dumps({"model": MODEL_ID, "frozen_encoder": True, "classifier": "StandardScaler + LogisticRegression(C=1, balanced)", "variants": summaries}, indent=2) + "\n", encoding="utf-8")


def export_and_time() -> None:
    """Export the frozen encoder to ONNX, quantise to int8 and time CPU inference (sizes and times only)."""
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import Wav2Vec2Model

    MODELS.mkdir(parents=True, exist_ok=True)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID, cache_dir=CACHE, local_files_only=True).eval()

    class LastHidden(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_values):
            return self.inner(input_values).last_hidden_state

    fp32 = MODELS / "wav2vec2_base_encoder_fp32.onnx"
    int8 = MODELS / "wav2vec2_base_encoder_int8.onnx"
    dummy = torch.zeros(1, 56000)
    torch.onnx.export(LastHidden(model), (dummy,), str(fp32), input_names=["input_values"], output_names=["last_hidden_state"],
                      dynamic_axes={"input_values": {0: "batch", 1: "samples"}, "last_hidden_state": {0: "batch", 1: "frames"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    session = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    clip = np.random.default_rng(0).standard_normal((1, 56000)).astype(np.float32) * 0.05
    session.run(None, {"input_values": clip})
    times = []
    for _ in range(10):
        started = time.perf_counter()
        session.run(None, {"input_values": clip})
        times.append(time.perf_counter() - started)
    report = {
        "fp32_onnx_bytes": fp32.stat().st_size,
        "int8_onnx_bytes": int8.stat().st_size,
        "int8_onnx_mb": round(int8.stat().st_size / 1e6, 1),
        "onnxruntime_cpu_seconds_per_3_5s_clip_median": round(float(np.median(times)), 3),
        "onnxruntime_cpu_seconds_per_clip_max": round(float(np.max(times)), 3),
        "threads": "onnxruntime default",
        "note": "Random input used for timing; cost does not depend on content.",
    }
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    (ONNX_DIR / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract", "evaluate", "export", "all"], default="all")
    args = parser.parse_args()
    METADATA.mkdir(parents=True, exist_ok=True)
    (METADATA / "cv_predictions").mkdir(exist_ok=True)
    if args.stage in ("extract", "all"):
        extract()
    if args.stage in ("evaluate", "all"):
        evaluate()
    if args.stage in ("export", "all"):
        export_and_time()


if __name__ == "__main__":
    main()
