"""Cold-start and warm prediction time for the Wav2Vec2 path, in fresh processes.

Cold start = a new Python process, from import to the first finished prediction (includes imports,
ONNX session creation and the first inference). Warm = median of repeated predictions in the same process.
Usage: python ml/experiments/retrain/bench_latency.py --threads 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHILD = r'''
import json, os, sys, time
t0 = time.perf_counter()
sys.path.insert(0, os.getcwd())
from ml.src import wav2vec2_inference as w2v
from ml.src.light_features import read_wav, preprocess_waveform
clip = sys.argv[1]
samples, rate = read_wav(clip)
waveform = preprocess_waveform(samples, rate)
w2v.predict_waveform(waveform)
cold = time.perf_counter() - t0
times = []
for _ in range(8):
    t = time.perf_counter(); w2v.predict_waveform(waveform); times.append(time.perf_counter() - t)
times.sort()
print(json.dumps({"cold_start_seconds": round(cold, 2), "warm_median_seconds": round(times[len(times)//2], 3), "warm_max_seconds": round(times[-1], 3)}))
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    clip = ROOT / "ml" / "tests" / "golden" / "golden_reference.json"
    first = json.loads(clip.read_text(encoding="utf-8"))["clips"][0]["relative_path"]
    results = {}
    for threads in args.threads:
        env = dict(os.environ, SER_ONNX_THREADS=str(threads))
        out = subprocess.run([sys.executable, "-c", CHILD, str(ROOT / first)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
        line = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if not line:
            raise SystemExit(out.stderr[-2000:])
        results[f"threads_{threads}"] = json.loads(line[-1])
        print(threads, results[f"threads_{threads}"], flush=True)
    target = ROOT / "ml" / "metadata" / "retrain" / "latency.json"
    target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
