"""Golden references for the 5-class model, on the 20 RAVDESS golden clips (actors 01-20 only).

Written to ml/tests/golden/wav2vec2_golden_5class.npz:
  waveform            deployed preprocessing output (fitted 56,000 samples)
  fp32_features       training path: PyTorch fp32 Wav2Vec2 + HF extractor, average over layers
  deployed_features   shipped path: int8-conv ONNX encoder + numpy normalisation, average over layers
  sklearn_probs       training path: sklearn pipeline (StandardScaler + LogisticRegression C=0.1) trained on
                      the same development data as the artifact, applied to deployed_features
  deployed_probs      shipped numpy classifier on deployed_features
  class_index         predicted class from the shipped path
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from ml.src import light_features, wav2vec2_inference as w2v  # noqa: E402
from ml.experiments.more_data.train_final_5class import dev_data  # noqa: E402

ROOT = HERE.parents[2]


def main() -> None:
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

    golden_dir = ROOT / "ml" / "tests" / "golden"
    clips = json.loads((golden_dir / "golden_reference.json").read_text(encoding="utf-8"))["clips"]
    assert all(int(c["actor_id"]) <= 20 for c in clips), "golden set must be actors 01-20"
    cache = ROOT / "ml" / ".cache" / "huggingface"
    extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base", cache_dir=cache, local_files_only=True)
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", cache_dir=cache, local_files_only=True).eval()

    features, labels, _ = dev_data()
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000, random_state=42))])
    pipeline.fit(features, labels)

    waveforms, fp32, deployed = [], [], []
    for clip in clips:
        samples, rate = light_features.read_wav(ROOT / clip["relative_path"])
        waveform = light_features.preprocess_waveform(samples, rate)
        waveforms.append(waveform)
        inputs = extractor(waveform, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(inputs.input_values, output_hidden_states=True).hidden_states
        fp32.append(np.stack([h.mean(dim=1)[0].numpy() for h in hidden]).mean(axis=0))
        deployed.append(w2v.embed(waveform))
    fp32 = np.stack(fp32)
    deployed = np.stack(deployed)
    sklearn_probs = pipeline.predict_proba(deployed)
    deployed_probs = w2v.classifier_probabilities(deployed, "5")
    np.savez(golden_dir / "wav2vec2_golden_5class.npz", waveform=np.stack(waveforms).astype(np.float32), fp32_features=fp32,
             deployed_features=deployed, sklearn_probs=sklearn_probs, deployed_probs=deployed_probs,
             class_index=deployed_probs.argmax(axis=1))
    summary = {
        "clips": len(clips),
        "label_set": "5",
        "classes": list(w2v.LABEL_SETS["5"]),
        "sklearn_vs_shipped_max_abs_prob_diff": float(np.max(np.abs(sklearn_probs - deployed_probs))),
        "fp32_vs_deployed_feature_max_relative_error": float(np.max(np.abs(fp32 - deployed)) / np.max(np.abs(fp32))),
        "fp32_path_class_agreement_with_deployed": int(np.sum(pipeline.predict(fp32) == deployed_probs.argmax(axis=1))),
    }
    (golden_dir / "wav2vec2_golden_5class.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
