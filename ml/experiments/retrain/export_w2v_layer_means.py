"""Export the frozen Wav2Vec2-base encoder for the chosen features (average over layers of time-mean).

The graph takes a normalised 56,000-sample waveform batch and returns the
time-mean of each of the 13 hidden-state layers, shaped (13, batch, 768).
numpy then averages over layers. Per-clip zero-mean/unit-variance normalisation
is done in numpy outside the graph, so the runtime needs no transformers or torch.

Writes (git-ignored working copies) to ml/models/retrain/:
  w2v_layer_means_fp32.onnx, w2v_layer_means_int8.onnx
and prints the max difference between the exported graph and PyTorch.

Run from the project root:
    .venv\\Scripts\\python.exe ml\\experiments\\retrain\\export_w2v_layer_means.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import torch  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from transformers import Wav2Vec2Model  # noqa: E402

from common import ROOT  # noqa: E402

MODEL_ID = "facebook/wav2vec2-base"
CACHE = ROOT / "ml" / ".cache" / "huggingface"
OUT = ROOT / "ml" / "models" / "retrain"


class LayerMeans(torch.nn.Module):
    def __init__(self, inner: Wav2Vec2Model):
        super().__init__()
        self.inner = inner

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.inner(input_values, output_hidden_states=True).hidden_states
        return torch.stack([h.mean(dim=1) for h in hidden_states], dim=0)


def normalise_numpy(waveform: np.ndarray) -> np.ndarray:
    """HF Wav2Vec2FeatureExtractor(do_normalize=True): (x - mean) / sqrt(var + 1e-7), population variance."""
    x = np.asarray(waveform, dtype=np.float64)
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-7)).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID, cache_dir=CACHE, local_files_only=True).eval()
    wrapper = LayerMeans(model).eval()
    fp32 = OUT / "w2v_layer_means_fp32.onnx"
    int8 = OUT / "w2v_layer_means_int8.onnx"
    dummy = torch.zeros(1, 56000)
    torch.onnx.export(
        wrapper, (dummy,), str(fp32),
        input_names=["input_values"], output_names=["layer_means"],
        dynamic_axes={"input_values": {0: "batch", 1: "samples"}, "layer_means": {1: "batch"}},
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    rng = np.random.default_rng(7)
    clip = normalise_numpy(rng.standard_normal(56000).astype(np.float32) * 0.05)[None, :]
    with torch.inference_mode():
        reference = wrapper(torch.from_numpy(clip)).numpy()
    report = {}
    for name, path in (("fp32", fp32), ("int8", int8)):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = session.run(None, {"input_values": clip})[0]
        report[name] = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "max_abs_diff_vs_pytorch": float(np.max(np.abs(out - reference))),
            "output_shape": list(out.shape),
        }
    print(json.dumps(report, indent=2))
    (OUT / "export_layer_means_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
