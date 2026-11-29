"""Try quantisation variants of the layer-mean Wav2Vec2 graph and measure feature error on a few clips.

Compares each variant's layer average with the cached fp32 features (wav2vec2_hidden_states.npz),
using the same numpy normalisation as the deployed path. Writes variant files to ml/models/retrain/variants/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

from common import PROCESSED, ROOT  # noqa: E402
from embed_w2v_onnx import normalise_numpy, rows_for  # noqa: E402

from ml.src import light_features  # noqa: E402

MODELS = ROOT / "ml" / "models" / "retrain"
VARIANTS = MODELS / "variants"
FP32 = MODELS / "w2v_layer_means_fp32.onnx"
CLIPS = [0, 100, 300, 600, 900]


def error_on_clips(path: Path, cache_means: np.ndarray, rows: list[dict[str, str]]) -> dict[str, float]:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    errors, averages = [], []
    for index in CLIPS:
        samples, rate = light_features.read_wav(ROOT / rows[index]["relative_path"])
        waveform = light_features.preprocess_waveform(samples, rate)
        out = session.run(None, {"input_values": normalise_numpy(waveform)[None, :]})[0][:, 0, :]
        reference = cache_means[index]
        errors.append(float(np.abs(out - reference).max() / np.abs(reference).max()))
        averages.append(float(np.abs(out.mean(0) - reference.mean(0)).max() / np.abs(reference.mean(0)).max()))
    return {"max_relative_error_per_layer": max(errors), "max_relative_error_layer_average": max(averages)}


def main() -> None:
    VARIANTS.mkdir(parents=True, exist_ok=True)
    cache = np.load(PROCESSED / "wav2vec2_hidden_states.npz")
    rows = rows_for("development")
    cache_means = cache["layer_means"]
    results = {}

    per_channel = VARIANTS / "int8_per_channel.onnx"
    quantize_dynamic(str(FP32), str(per_channel), weight_type=QuantType.QInt8, per_channel=True)
    results["int8_per_channel"] = {"bytes": per_channel.stat().st_size, **error_on_clips(per_channel, cache_means, rows)}

    model = onnx.load(str(FP32))
    excluded = [n.name for n in model.graph.node if "feature_extractor" in n.name or "feature_projection" in n.name or "/conv" in n.name.lower()]
    excl = VARIANTS / "int8_conv_fp32.onnx"
    quantize_dynamic(str(FP32), str(excl), weight_type=QuantType.QInt8, nodes_to_exclude=excluded)
    results["int8_conv_frontend_fp32"] = {"bytes": excl.stat().st_size, "excluded_nodes": len(excluded), **error_on_clips(excl, cache_means, rows)}

    from onnxruntime.transformers.float16 import convert_float_to_float16

    fp16_model = convert_float_to_float16(model, keep_io_types=True)
    fp16 = VARIANTS / "fp16.onnx"
    onnx.save(fp16_model, str(fp16))
    results["fp16"] = {"bytes": fp16.stat().st_size, **error_on_clips(fp16, cache_means, rows)}

    results["fp32_reference"] = {"bytes": FP32.stat().st_size, **error_on_clips(FP32, cache_means, rows)}
    print(json.dumps(results, indent=2))
    (VARIANTS / "variant_report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
