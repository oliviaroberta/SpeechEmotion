"""Golden references for the Wav2Vec2 model, from the 20 CNN golden clips (actors 01-20 only).

Stored in ml/tests/golden/wav2vec2_golden.npz:
  waveform              deployed preprocessing output (56,000 samples)
  fp32_features         training path: PyTorch fp32 Wav2Vec2 + HF feature extractor, average over layers
  deployed_features     shipped path: int8-conv ONNX encoder + numpy normalisation, average over layers
  sklearn_probs         training path classifier (sklearn pipeline fitted on the 1200 dev clips) applied to deployed_features
  deployed_probs        shipped numpy classifier applied to deployed_features
  class_index           predicted class from the shipped path
Run from the project root with the venv that has torch and transformers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

from common import PROCESSED, ROOT, CLASS_ORDER  # noqa: E402

from ml.src import light_features, wav2vec2_inference as w2v  # noqa: E402


def main() -> None:
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    golden_dir = ROOT / "ml" / "tests" / "golden"
    clips = json.loads((golden_dir / "golden_reference.json").read_text(encoding="utf-8"))["clips"]
    assert all(int(c["actor_id"]) <= 20 for c in clips), "golden set must be actors 01-20"
    cache = ROOT / "ml" / ".cache" / "huggingface"
    extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base", cache_dir=cache, local_files_only=True)
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", cache_dir=cache, local_files_only=True).eval()

    # Training-path classifier: sklearn pipeline on the same deployed features used to train the shipped classifier.
    dev = np.load(PROCESSED / "embeddings" / "development_int8_conv_fp32_0of1.npz")
    dev_features = dev["layer_means"].mean(axis=1).astype(np.float64)
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=42))])
    pipeline.fit(dev_features, dev["labels"])

    waveforms, fp32_features, deployed_features = [], [], []
    for clip in clips:
        samples, rate = light_features.read_wav(ROOT / clip["relative_path"])
        waveform = light_features.preprocess_waveform(samples, rate)
        waveforms.append(waveform)
        inputs = extractor(waveform, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(inputs.input_values, output_hidden_states=True).hidden_states
        fp32_features.append(np.stack([h.mean(dim=1)[0].numpy() for h in hidden]).mean(axis=0))
        deployed_features.append(w2v.embed(waveform))

    deployed_features = np.stack(deployed_features)
    fp32_features = np.stack(fp32_features)
    sklearn_probs = pipeline.predict_proba(deployed_features)
    deployed_probs = w2v.classifier_probabilities(deployed_features)
    out = golden_dir / "wav2vec2_golden.npz"
    np.savez(out, waveform=np.stack(waveforms).astype(np.float32), fp32_features=fp32_features, deployed_features=deployed_features,
             sklearn_probs=sklearn_probs, deployed_probs=deployed_probs, class_index=deployed_probs.argmax(axis=1))
    summary = {
        "clips": len(clips),
        "classes": list(CLASS_ORDER),
        "fp32_vs_deployed_feature_max_relative_error": float(np.max(np.abs(fp32_features - deployed_features)) / np.max(np.abs(fp32_features))),
        "sklearn_vs_numpy_max_abs_prob_diff": float(np.max(np.abs(sklearn_probs - deployed_probs))),
        "fp32_path_class_agreement_with_deployed": int(np.sum(pipeline.predict(fp32_features) == deployed_probs.argmax(axis=1))),
    }
    (golden_dir / "wav2vec2_golden.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
