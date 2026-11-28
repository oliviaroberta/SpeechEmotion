"""Export the frozen Keras CNN to float32 ONNX for TensorFlow-free inference.

Writes ml/artifacts/inference/cnn_reduced_regularization.onnx and checks it
against the Keras model on the golden normalized features. No weights are
changed and no quantisation is applied.

Run from the project root:
    .venv\\Scripts\\python.exe ml\\src\\export_inference_onnx.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

ARTIFACT_DIR = ROOT / "ml" / "artifacts" / "inference"
KERAS_PATH = ARTIFACT_DIR / "cnn_reduced_regularization.keras"
ONNX_PATH = ARTIFACT_DIR / "cnn_reduced_regularization.onnx"
GOLDEN_PATH = ROOT / "ml" / "tests" / "golden" / "golden_reference.npz"
OPSET = 17


def main() -> None:
    import onnx
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    from cnn_model import SpectrogramMasking  # noqa: F401  (registers the custom layer)

    model = tf.keras.models.load_model(KERAS_PATH, compile=False)
    spec = (tf.TensorSpec((None, 64, 219, 1), tf.float32, name="log_mel"),)
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=OPSET, output_path=str(ONNX_PATH))
    onnx.checker.check_model(str(ONNX_PATH))

    golden = np.load(GOLDEN_PATH)
    features = golden["normalized_feature"][..., None].astype(np.float32)
    keras_probs = model(features, training=False).numpy()

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    onnx_probs = session.run(None, {session.get_inputs()[0].name: features})[0]
    print("input:", session.get_inputs()[0].name, session.get_inputs()[0].shape)
    print("output:", session.get_outputs()[0].name, session.get_outputs()[0].shape)
    print("max |keras - onnx| probability diff:", float(np.max(np.abs(keras_probs - onnx_probs))))
    print("same argmax on golden set:", bool(np.array_equal(keras_probs.argmax(1), onnx_probs.argmax(1))))
    print("onnx size bytes:", ONNX_PATH.stat().st_size)


if __name__ == "__main__":
    main()
