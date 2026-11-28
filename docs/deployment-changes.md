# Deployment Changes: Making the Model Light Enough for Free Hosting

## Summary

The emotion-recognition model originally ran in TensorFlow, and its audio features were computed with librosa. Those two libraries are very large, and the backend could not be deployed on Vercel's free plan. The deployed backend now uses:

- **ONNX Runtime** instead of TensorFlow to run the same CNN.
- **numpy and soxr** instead of librosa to compute the audio features.

The model itself is unchanged. The weights were not retrained, tuned or re-evaluated. The new pipeline gives the same predictions as the original on a set of reference recordings, within the numerical precision of the two implementations.

## Why the Original Backend Was Too Big

The original runtime installed TensorFlow 2.21 and librosa 0.11 with their dependencies. TensorFlow includes its own compiled GPU/CPU kernels, Keras, protobuf and many other packages. librosa brings numba and llvmlite (a compiler), scipy and scikit-learn. Together these are far larger than the limit for a free Vercel Python function.

The model needs only three things at inference time: a convolution network, a fixed filterbank, and the normalization numbers. TensorFlow and librosa were only needed to run that network and to build the spectrogram. Both can be replaced without changing the result.

## What Changed, Step by Step

### 1. Keras model to ONNX

The Keras model (`cnn_reduced_regularization.keras`) was exported to ONNX (`cnn_reduced_regularization.onnx`) with tf2onnx 1.17.0. The export is float32, with no quantisation, so no precision is lost on purpose. ONNX is a standard format for neural networks. ONNX Runtime can run it without TensorFlow.

The network is small: three convolution blocks, global average pooling, a 64-unit dense layer and an 8-way softmax. Dropout layers do nothing at inference time.

The ONNX file's SHA-256 is recorded in `ml/artifacts/inference/manifest.json`. The app checks the hash before loading the model.

### 2. librosa replaced by numpy at inference time

librosa was used for three things at inference time:

| Step | Original (librosa) | Now (numpy/soxr) |
|---|---|---|
| Resampling to 16 kHz | `librosa.resample(res_type="soxr_hq")` | `soxr.resample(quality="soxr_hq")`, then the same length fix and float32 cast |
| Silence trimming | `librosa.effects.trim(top_db=40)` | RMS frames, dB relative to the peak, threshold at -40 dB |
| Log-Mel spectrogram | `librosa.feature.melspectrogram` + `power_to_db` | numpy STFT, precomputed mel filterbank, numpy dB conversion |

The cropping and zero-padding to 56,000 samples, and the normalization with the training-only statistics, were already plain numpy and were kept.

Librosa was not removed from the training code. It is still used to build the mel filterbank once, in `ml/src/build_logmel_filterbank.py`, and that filterbank is saved as `logmel_filterbank.npz`. The runtime only loads the saved numbers.

### 3. Recording settings in the browser

The browser's microphone pipeline applies automatic gain control, echo cancellation and noise suppression by default. These change the loudness and pitch of the voice, which are the cues the model learned from. The frontend now requests the microphone with all three turned off. Browsers can still ignore a constraint they don't support.

### 4. Slim dependencies and bundle exclusions

`requirements/runtime.txt` now lists only what the API needs: FastAPI, uvicorn, python-multipart, numpy, soundfile, soxr and onnxruntime. The exact resolved versions are in `requirements/runtime-lock.txt`. Training packages stay in `requirements/ml.txt`.

`vercel.json` excludes the training code, data, notebooks, tests, the frontend and the TensorFlow model from the function bundle. `VERCEL_SUPPORT_LARGE_FUNCTIONS` is no longer needed.

## How Correctness Was Checked

This is the most important part of the change, so the checks were done in layers.

1. **Golden reference, made with the original code.** `ml/src/generate_golden_reference.py` ran the original TensorFlow/librosa pipeline on 20 RAVDESS recordings from the training and validation actors (01–20). For each recording it saved the waveform after preprocessing, the Log-Mel spectrogram, the normalized model input, the probability vector and the predicted class. The clips were chosen with a fixed random seed, with two per emotion plus extra clips for stereo, long (cropped) and short (padded) recordings. Test actors 21–24 were never used.

2. **ONNX against Keras (`ml/tests/test_onnx_parity.py`).** On the 20 normalized model inputs from the golden set, the ONNX model gave the same class for every clip. The largest probability difference was **3.6 × 10⁻⁷**, against a tolerance of 1 × 10⁻⁴.

3. **numpy audio path against librosa (same test file).** The numpy preprocessing was run on the original WAV files and compared with the golden arrays:
   - Waveform after resampling, trimming and cropping/padding: largest difference **0.0** (tolerance 1 × 10⁻⁵).
   - Log-Mel spectrogram: largest difference **0.0** (tolerance 1 × 10⁻³ dB).
   - Predicted class and probabilities for all 20 clips: identical class, largest probability difference **3.6 × 10⁻⁷**.

   The differences are exactly zero because the numpy code performs the same floating-point operations in the same order as librosa, and uses the same soxr resampler and the same precomputed filterbank. The tolerances are kept as a guard for future changes.

4. **End-to-end over HTTP.** With the new backend running locally, the 20 golden WAV files were posted to `POST /api/v1/predict`. All returned the golden class, the largest probability difference was 3.6 × 10⁻⁷, and each request took about 400 ms on the development laptop.

5. **Frontend.** The existing 28 frontend tests and one new test for the microphone constraints pass. Lint and the production build also pass.

## Size Before and After

Measured with `pip install --target` into an empty folder, using Linux x86_64 wheels for Python 3.12 (the Vercel target):

| Runtime | Uncompressed size |
|---|---|
| Before: TensorFlow + librosa + API | **2,466.7 MB** (35,917 files), above Vercel's 500 MB standard limit |
| After: ONNX Runtime + numpy + soxr + API | **168.2 MB** (3,000 files) |

Vercel's limit for a standard Python function is 500 MB uncompressed. The slim runtime is well under it, so the large-function option is not needed. Measured on Windows Python 3.11 for the local demo, the same runtime is 130.6 MB.

The function bundle is the installed runtime plus the application's own files. After the `vercel.json` exclusions, the application files are about 0.46 MB across 28 files: the backend, the inference code, the ONNX model, the filterbank and the normalization data. The total is therefore about 169 MB uncompressed, well under the 500 MB limit. The exclusion list leaves out about 2.5 MB of other project files, plus the frontend and the docs.

This is an estimate from the file list, not a Vercel build. Vercel's build report should be checked after the first deployment.

## Limits and Honest Caveats

- The parity checks use the RAVDESS recordings, which are 48 kHz mono or stereo PCM_16. Browser recordings are at the browser's own rate. The resampler handles any rate, but the numpy path has only been checked on the WAV files above and on live HTTP calls with those files.
- The model's accuracy is unchanged: 46.7% on the held-out test actors. The deployment work did not improve it.
- Confidence is the model's softmax probability. It is not a guarantee of correctness.
- Vercel's limits and the free plan's terms can change. Check them before relying on a specific number.

## Glossary for the Defense

- **Inference:** using a trained model to make predictions. Training is separate.
- **ONNX:** an open file format for neural networks. ONNX Runtime runs it, usually with much less memory and install size than TensorFlow.
- **Log-Mel spectrogram:** a picture of sound. Time runs along one axis, frequency along the other, using the mel scale that matches human hearing. Its values are in decibels.
- **Parity test:** a test that checks two implementations give the same result on the same input.
- **Golden reference:** the saved outputs of the original implementation, used as the standard the new one must match.
