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

## Features Added Later: Formats, Sign-In, Theme and History

These changes sit on top of the slim inference work. The model, the features and the predictions are unchanged. They are about how people use the app.

### Other audio formats

People often have MP3 or M4A files, not WAV. The browser now converts them before upload:

1. The browser decodes the file with the Web Audio API, which is built into the browser.
2. It averages the channels to mono.
3. It writes a 16-bit WAV at the file's **original sample rate**, which is the only format the backend accepts.
4. The backend resamples to 16 kHz with the same soxr method used for the training recordings.

The browser resamples to 16 kHz itself only when the source-rate WAV would be over 4 MiB. Then it is the 16 kHz audio that is sent. This keeps the normal path identical to training, and reserves the lower rate for files that would otherwise not fit. A WAV file of 4 MiB or less is sent unchanged, and a larger WAV goes through the same conversion. Recordings that are still too large at 16 kHz are rejected with the 131-second limit. We chose to reject rather than trim, so the user always knows what was analysed.

**Why this order:** an earlier version always resampled in the browser and then rounded to 16 bits. That rounding was the largest source of change. The FLAC copies moved by up to 0.047 in probability. Writing at the source rate removes that step, and the FLAC copies now match the golden probabilities to 3 × 10⁻⁶.

**Checked result:** we converted the 20 golden clips (actors 01–20) to MP3, Opus and FLAC, and ran each copy through the same steps. The predicted class was the same as the original WAV for all 60 copies. The largest probability differences were 0.034 for MP3 and 0.072 for Opus. Those come from the lossy codecs, not from the conversion. The mean differences were 0.012 for MP3 and 0.031 for Opus.

**Not checked:** the conversion script uses libsndfile, not ffmpeg, and not the browser's own decoder. The browser path has been unit-tested with mocked decoding, but not run in a real browser with real files. Browsers can also decode differently, and Safari may refuse some OGG or Opus files.

### Demo sign-in

The app has one demo account, set with `DEMO_USERNAME` and `DEMO_PASSWORD`. Signing in returns a token signed with HMAC-SHA256 using `AUTH_SECRET`. The token holds the username and an expiry time of 8 hours. The backend checks the token on every prediction request, and returns 401 when it is missing, changed or expired. Both username and password are compared in constant time, and the backend uses only Python's standard library.

In production the backend will not start without the three settings, so the app cannot quietly run with a known password. In local development it falls back to `demo` / `demo123`, with a warning in the log.

**Limits, to say plainly during the defence:**

- This is demonstration access, not production authentication. There is one shared account, the password is not hashed (it is compared directly), and there is no rate limiting, lockout, password reset or user management.
- Tokens cannot be revoked. A token stays valid until it expires, even after logout. Logout clears the token in the browser and writes a log line on the server.
- The browser keeps the token in `sessionStorage`, so it is lost when the tab closes. Any script running on the page could read it, which is normal for this kind of token in a single-page app, but it is a reason not to treat this as secure storage.
- Anyone who knows `AUTH_SECRET` can forge tokens. Keep it out of the code and rotate it if it leaks.

### Neutral theme

The colours are CSS variables at the top of `frontend/src/index.css`. Changing the brand means changing those values in one place. The palette was checked against WCAG AA, with text at least 4.5:1 and interface edges and graphics at least 3:1. The lowest text pair is muted grey on white at 7.7:1. The favicon is now a neutral charcoal icon.

### History and the audit log

Every sign-in, sign-out and emotion check is saved in the browser's `localStorage`. The History page shows them newest first, with filters, CSV export and a confirmed clear. Each emotion check keeps all eight scores. The backend writes one JSON line per sign-in, sign-out and prediction to standard output, which Vercel collects in its logs. Audio is never logged.

**Limits:**

- History lives only in this browser. Another browser, another device or clearing site data will not show it. It is not a central audit trail.
- Anyone using the same browser can read or edit it, because it is ordinary browser storage. The server log is the more trustworthy record, but Vercel log retention depends on the plan.
- The 500-entry cap is a guard against filling storage. Older entries are dropped first.

## Glossary for the Defense

- **Inference:** using a trained model to make predictions. Training is separate.
- **ONNX:** an open file format for neural networks. ONNX Runtime runs it, usually with much less memory and install size than TensorFlow.
- **Log-Mel spectrogram:** a picture of sound. Time runs along one axis, frequency along the other, using the mel scale that matches human hearing. Its values are in decibels.
- **Parity test:** a test that checks two implementations give the same result on the same input.
- **Golden reference:** the saved outputs of the original implementation, used as the standard the new one must match.

## Wav2Vec2 model: what changed and what to check before deploying

This section covers the retrained model that is on the `retrain` branch. Nothing is deployed yet.

### What the backend runs

- `SER_MODEL=wav2vec2` (the default) runs the frozen Wav2Vec2-base encoder as an int8 ONNX graph with the convolutional front-end kept in fp32, then a numpy logistic-regression classifier.
- `SER_MODEL=cnn` runs the previously deployed CNN, unchanged. Use it if the Wav2Vec2 path is too slow on Vercel.
- The API contract is unchanged. An unknown `SER_MODEL` value stops the app at start-up with a clear message.
- The runtime needs only numpy, soundfile, soxr, onnxruntime and FastAPI. It does not import torch, transformers, librosa, scipy, sklearn or TensorFlow. A test checks the imports.

### Git LFS: the 123 MB encoder

- GitHub blocks files over 100 MiB in normal git, so the encoder (123 MB) is stored with **Git LFS**. The repository holds a small pointer file, and the real file lives in LFS storage. The `.gitattributes` rule covers this file.
- **Enable LFS for the backend Vercel project:** open the project in the Vercel dashboard, then go to Project Settings and find the Git settings for the project. Turn on Git LFS support, then **redeploy**. Changing the toggle alone does not change an existing deployment. The exact menu path could not be verified from here, so check it in the dashboard.
- **Fail-safe:** if the build does not fetch the real file, the function sees the LFS pointer text instead of the model. At start-up it refuses to run and logs: *"The model file is a Git LFS pointer, not the model. Enable Git LFS for this Vercel project (Project Settings > Git > Git LFS), redeploy, and make sure the build fetches LFS objects."* A test covers this. The check is also run before any prediction.

### Limits of GitHub LFS (not verified)

I could not read GitHub's current LFS billing page from this environment, so these figures come from memory and need checking before you rely on them:

- Free accounts are commonly quoted as **1 GB of LFS storage** and **1 GB of LFS bandwidth per month**.
- If the bandwidth figure is right, each full download of the 123 MB file costs about 123 MB of quota. That is about **8 builds per month** if every Vercel build downloads the file. Vercel's caching of LFS objects is not documented in what I could read, so the real number may be better or worse.
- If the quota is tight, the alternative is to download the encoder from a Hugging Face model repository at build time or on cold start. Trade-offs: a cold start would download 123 MB every time the function starts, which adds seconds and depends on Hugging Face's availability; the download would need a hash check and a writable cache location; and the build would depend on a second host. I have not implemented this. Ask before I do.

### Bundle size

| Part | Uncompressed size |
|---|---|
| Python runtime (numpy, onnxruntime, FastAPI, soundfile, soxr, uvicorn) | 168 MB |
| Wav2Vec2 encoder (int8, conv front-end fp32) | 123 MB |
| Classifier and CNN fallback | under 1 MB |
| **Total (estimate)** | **about 292 MB** |

The standard Python function limit is 500 MB uncompressed, so this fits without `VERCEL_SUPPORT_LARGE_FUNCTIONS`. The experiment folders, the training data and the fp32 and fp16 working copies are excluded in `vercel.json`.

### Speed

Local numbers, one 3.5-second clip: with 2 threads, cold start 2.2 s and warm prediction 0.62 s; with 1 thread, 3.2 s and 0.97 s. Vercel's CPU is unknown, so these are estimates. The earlier figure of about 2.6 s per clip came from a broken default int8 graph and should not be used. If Vercel is too slow, switch to `SER_MODEL=cnn`.

### Consistency checks run

- Numpy classifier against the sklearn pipeline: identical probabilities (difference 0).
- ONNX encoder against the stored features: agreement within 1e-4.
- End-to-end through the API on the 20 golden clips: 0 class mismatches, maximum probability difference 2e-16.
- CNN fallback through the API: 0 mismatches on its 20 golden clips.
- Floating-point fp32 path against the shipped int8 path: the same class on all 20 golden clips.

### Recording evaluation

`ml/experiments/retrain/evaluate_recordings.py` reads `recordings/` and scores each file. The file name starts with the emotion, for example `angry_olivia_01.wav`. WAV, MP3, FLAC, OGG and Opus are read with libsndfile. M4A and AAC need ffmpeg (install it with `winget install --id Gyan.FFmpeg`). The folder was not present when this was written, so no own-voice results are reported yet.

## Five-emotion model (more-data branch)

### What changed for the app

- **Default labels are five:** neutral (including calm), happy, sad, angry and surprised. The eight-label model is kept for `SER_LABEL_SET=8`.
- **Response shape:** `probabilities` is now a map keyed by the active labels, in label order, instead of eight fixed fields. The backend checks that the map has five or eight labels, that it sums to one, that the class index matches the emotion, and that the emotion is the most probable label. The response is otherwise unchanged.
- **New endpoint:** `GET /api/v1/labels` returns the active labels, the label set and the model name. It is public.
- **Frontend:** the result bars follow the labels in the response. The emotion chips and the history filters use the five current labels. History CSV columns use the eight-label names in a fixed order, and only the columns that appear in the history are written.
- **Known limitation:** if the backend is switched to `SER_LABEL_SET=8`, the chips and history filters still show the five labels, but result bars and history scores show all eight.

### Switches

| Setting | Effect |
|---|---|
| `SER_MODEL=wav2vec2` (default) | Wav2Vec2 encoder with the logistic-regression classifier |
| `SER_MODEL=cnn` | the previous CNN, eight labels only |
| `SER_LABEL_SET=5` (default) | five-class classifier (`wav2vec2_classifier_5class.npz`) |
| `SER_LABEL_SET=8` | previous eight-label classifier (`wav2vec2_classifier.npz`) |
| `SER_WINDOWING=0` (default) | single 3.5 s window, as shipped |
| `SER_WINDOWING=1` | trim silence and average over 3.5 s windows (not stable enough to enable by default) |

`SER_LABEL_SET=5` with `SER_MODEL=cnn` fails at start-up, because the CNN has eight labels. Invalid values also fail at start-up, with the reason in the logs.

### Checks run

- **Golden references:** the five-class API on the 20 RAVDESS golden clips gives 0 class mismatches, with a maximum probability difference of 1.2 × 10⁻¹⁵ from the stored references. The eight-label fallback gives 0 mismatches, with a maximum difference of 2.2 × 10⁻¹⁶.
- **Quantised encoder:** with the five-class classifier, the int8 encoder keeps the fp32 class on 17 of the 20 golden clips (it kept 20 of 20 with the eight-label model). That is recorded in the parity tests.
- **Windowing:** the change is about 0.22 in the largest probability on one clip, which is why windowing stays off by default.

### Data handling

- CREMA-D audio is downloaded to `ml/data/external/`, which is git-ignored. No audio is committed.
- `recordings/` (your own clips) is git-ignored.
- The repository holds only the classifier artifact, manifests, speaker ids, results and code. Feature embeddings are not committed.
