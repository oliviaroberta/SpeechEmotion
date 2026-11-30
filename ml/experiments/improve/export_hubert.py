"""Feasibility: export HuBERT-base (facebook/hubert-base-ls960, Apache-2.0) with the same layer-mean graph as the
shipped Wav2Vec2 encoder, quantise it the same way (int8 transformer, conv front-end fp32), and measure size, CPU
time and parity with PyTorch. Nothing is adopted here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from transformers import HubertModel  # noqa: E402

ROOT = HERE.parents[2]
CACHE = ROOT / "ml" / ".cache" / "huggingface"
OUT = ROOT / "ml" / "models" / "improve"
REPORT = ROOT / "ml" / "metadata" / "improve" / "hubert_feasibility.json"


class LayerMeans(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, input_values):
        hidden = self.inner(input_values, output_hidden_states=True).hidden_states
        return torch.stack([h.mean(dim=1) for h in hidden], dim=0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = HubertModel.from_pretrained("facebook/hubert-base-ls960", cache_dir=CACHE, local_files_only=True).eval()
    # Reference is computed BEFORE tracing: torch.onnx.export changed the model state in an earlier run.
    rng = np.random.default_rng(3)
    clip = rng.standard_normal(56000).astype(np.float32)
    clip = ((clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)).astype(np.float32)[None, :]
    with torch.inference_mode():
        reference = LayerMeans(model)(torch.from_numpy(clip)).numpy()
    fp32 = OUT / "hubert_layer_means_fp32.onnx"
    torch.onnx.export(LayerMeans(model), (torch.zeros(1, 56000),), str(fp32), input_names=["input_values"], output_names=["layer_means"],
                      dynamic_axes={"input_values": {0: "batch", 1: "samples"}, "layer_means": {1: "batch"}}, opset_version=17, dynamo=False)
    # Same recipe as the shipped encoder: quantise transformer weights, keep the conv front-end and projection in fp32.
    graph = onnx.load(str(fp32))
    excluded = [n.name for n in graph.graph.node if "feature_extractor" in n.name or "feature_projection" in n.name or "/conv" in n.name.lower()]
    int8 = OUT / "hubert_layer_means_int8conv.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, nodes_to_exclude=excluded)

    report = {"model": "facebook/hubert-base-ls960", "licence_tag": "Apache-2.0 (Hugging Face)", "params": sum(p.numel() for p in model.parameters()),
              "excluded_fp32_nodes": len(excluded)}
    for name, path in (("fp32", fp32), ("int8_conv_fp32", int8)):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = session.run(None, {"input_values": clip})[0]
        times = []
        session.run(None, {"input_values": clip})
        for _ in range(5):
            started = time.perf_counter()
            session.run(None, {"input_values": clip})
            times.append(time.perf_counter() - started)
        report[name] = {"bytes": path.stat().st_size, "mb": round(path.stat().st_size / 1e6, 1),
                        "max_abs_diff_vs_pytorch": float(np.max(np.abs(out - reference))),
                        "cpu_seconds_median_4_threads_default": round(float(np.median(times)), 3)}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
