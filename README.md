# Detecting Individuals' Emotions Based on Voice Using Artificial Intelligence

This project is a final-year project focused on recognizing human emotions from speech using artificial intelligence. It contains a frozen CNN, a lightweight FastAPI prediction API, and a React interface for WAV upload and browser microphone recording.

The deployed inference path does **not** use TensorFlow or librosa. The CNN runs as an ONNX model with ONNX Runtime, and the audio features are computed with numpy. Both are checked against the original TensorFlow/librosa pipeline; see [docs/deployment-changes.md](docs/deployment-changes.md) for the details.

## Prerequisites

- Python 3.11 (64-bit) for local development on Windows
- Node.js with npm for the frontend
- Python 3.12 is used by Vercel for the backend (set in the root `.python-version`)

## Run Locally on Windows

These steps run the demo without TensorFlow. The runtime install is about 130 MB.

Open PowerShell in the project root.

1. Create the virtual environment with Python 3.11:

   ```powershell
   py -3.11 -m venv .venv
   ```

2. Install the slim inference runtime:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements\runtime.txt
   ```

3. Start the API (leave this window open):

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```

   Check it at `http://127.0.0.1:8000/api/v1/health`. In a second window, run one prediction:

   ```powershell
   curl.exe -X POST http://127.0.0.1:8000/api/v1/predict -F "file=@ml\data\raw\ravdess\extracted\Actor_01\03-01-05-01-01-01-01.wav"
   ```

   Or run inference directly without the API:

   ```powershell
   .\.venv\Scripts\python.exe -m ml.src.light_inference ml\data\raw\ravdess\extracted\Actor_01\03-01-05-01-01-01-01.wav
   ```

4. Start the frontend in a second window:

   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

   Open `http://localhost:5173`. The frontend calls `http://127.0.0.1:8000` by default. To use another backend, copy `frontend/.env.example` to `frontend/.env.local` and set `VITE_API_BASE_URL`.

**Environment variables (optional locally).** Development mode already allows `http://localhost:5173` and `http://127.0.0.1:5173`. To set the allowlist explicitly in PowerShell:

```powershell
$env:ALLOWED_ORIGINS = "http://localhost:5173"
```

**Signing in.** The app asks for a username and password before analysis. For local runs with no settings, the documented development defaults are **username `demo`, password `demo123`**, and the API logs a warning that it is using them. The sign-in lasts 8 hours and is kept in `sessionStorage`, so it ends when the tab is closed.

**Authentication environment variables.**

| Variable | Where | Purpose |
|---|---|---|
| `DEMO_USERNAME`, `DEMO_PASSWORD` | Backend | The single demo account. Required in production. |
| `AUTH_SECRET` | Backend | Key for signing tokens (HMAC-SHA256). Required in production; at least 32 characters. |
| `ALLOWED_ORIGINS` | Backend | Frontend origins allowed by CORS, for example `http://localhost:5173`. |
| `VITE_API_BASE_URL` | Frontend | Backend URL, read at build time. Default `http://127.0.0.1:8000`. |

In production (`SER_ENVIRONMENT=production`) the backend refuses to start if `DEMO_USERNAME`, `DEMO_PASSWORD` or `AUTH_SECRET` is missing, or if `AUTH_SECRET` is shorter than 32 characters. The error message names the missing variables.

Microphone recording needs a secure context. `localhost` counts as secure, so use `http://localhost:5173`, not a LAN IP address.

Frontend checks:

```powershell
cd frontend
npm test
npm run lint
npm run build
```

Backend and ML checks from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
$env:PYTHONPATH = "ml\src"
.\.venv\Scripts\python.exe -m pytest backend\tests ml\tests -q
```

The older ML tests import their modules from `ml\src`, which is why `PYTHONPATH` is set. The ML tests that read RAVDESS audio and the ONNX parity tests need the raw dataset (see below). Without the dataset, the parity tests skip and say so. The TensorFlow-based tests also need the full ML environment.

## Deploy to Vercel (Free)

The backend and frontend are two separate Vercel projects, both created from this repository.

### 1. Backend project (FastAPI)

- **Root Directory:** the repository root (leave it empty or `./`).
- **Framework:** Other. Vercel detects the Python entry point `api/index.py`, which exports `backend.app.main:app`.
- **Environment variables:**

  ```text
  SER_ENVIRONMENT=production
  ALLOWED_ORIGINS=https://<your-frontend>.vercel.app
  SER_MAX_AUDIO_BYTES=4194304
  DEMO_USERNAME=<choose a username>
  DEMO_PASSWORD=<choose a strong password>
  AUTH_SECRET=<at least 32 random characters>
  ```

  `ALLOWED_ORIGINS` is a comma-separated list of exact frontend origins, with no trailing slash and no wildcard. Add `http://localhost:5173` as well if you want to test the local frontend against the deployed backend.

  Generate `AUTH_SECRET` with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. The backend refuses to start without `DEMO_USERNAME`, `DEMO_PASSWORD` and `AUTH_SECRET` in production. Set them before the first deployment, and redeploy after changing them, because they are read when the function starts.

- **Do not** set `VERCEL_SUPPORT_LARGE_FUNCTIONS`. The slim runtime is far below the standard Python limit.
- After deploying, check `https://<your-backend>.vercel.app/api/v1/health`.

Settings in the repository's `vercel.json` limit the function bundle to the inference code and the three frozen artifacts. Training code, data, notebooks, tests and the frontend are excluded.

### 2. Frontend project (React/Vite)

- **Root Directory:** `frontend`.
- **Environment variable:**

  ```text
  VITE_API_BASE_URL=https://<your-backend>.vercel.app
  ```

- Vite reads `VITE_*` variables at **build time**. If you change `VITE_API_BASE_URL`, **redeploy the frontend** (Deployments → Redeploy, or push a commit). Changing the variable alone does nothing to the existing build.
- `frontend/vercel.json` provides the single-page-app fallback routing.

### Free-plan limits to know about

- Vercel Functions accept request bodies up to **4.5 MB**. The app's 4 MiB upload limit stays under that. A one-minute recording is about 1.9 MB at 16 kHz, so it stays under the limit too.
- The Hobby plan's maximum function duration is **300 seconds**. This is set in `vercel.json`.
- The standard uncompressed bundle limit for Python functions is **500 MB**. The slim backend is about 168 MB uncompressed on Linux (see the deployment notes).

## Backend API

- `GET /api/v1/health` returns service status (public).
- `POST /api/v1/login` takes a JSON body with `username` and `password` and returns a bearer token that lasts 8 hours. Wrong credentials return 401.
- `POST /api/v1/predict` accepts one WAV file in the multipart field `file`. It needs the header `Authorization: Bearer <token>`. A missing, invalid, tampered or expired token returns 401.
- `POST /api/v1/logout` records the sign-out in the server log. Tokens are stateless, so the browser also discards its copy.

A successful response contains `emotion`, `class_index`, `confidence`, eight `probabilities`, and `model.identifier` and `model.version`. The endpoint accepts RIFF/WAVE files up to 4 MiB by default; set `SER_MAX_AUDIO_BYTES` to change the limit. Only PCM_16 WAV files with one or two channels are supported. Other sample rates are resampled to 16 kHz.

Confidence is the selected model's softmax probability. It is not a guarantee that the predicted emotion is correct.

## Supported Audio Formats

Uploads accept **WAV, MP3, M4A, AAC, OGG, Opus, WebM and FLAC**. The browser does the conversion, and the backend still only accepts WAV:

- A WAV file of 4 MiB or less is sent unchanged. A WAV larger than 4 MiB goes through the same browser conversion as the other formats.
- Any other file, or a larger WAV, is decoded with the Web Audio API, mixed to mono and written as 16-bit WAV **at its original sample rate**. The backend then resamples to 16 kHz, as it does for the training recordings.
- Only if that WAV would exceed 4 MiB is the audio resampled to 16 kHz first. A 48 kHz recording, for example, fits in about 43 seconds at its original rate, and in 131 seconds at 16 kHz. The app says which rate it used.
- Files over 25 MiB are rejected before decoding.
- If the file is still too large at 16 kHz, it is rejected with a message stating the **131-second** limit. Trim the file and try again.
- Browsers differ in what they can decode. Safari, for example, may not decode some OGG or Opus files. The app then says so and suggests converting to WAV or MP3.

Compressed uploads can still differ slightly from the same recording uploaded as WAV, because MP3 and Opus are lossy. In our checks the predicted class stayed the same for all 20 test clips in every format. See [docs/deployment-changes.md](docs/deployment-changes.md).

## History and Audit Log

After you sign in, the **History** page lists sign-ins, sign-outs and emotion checks, newest first. Each emotion check shows the source, the recording length, the top emotion, the confidence and all eight scores.

- History is stored **in this browser only** (`localStorage`). Other browsers, other devices and clearing site data do not share it. It keeps the newest 500 entries.
- You can filter by emotion and user, export the visible entries as CSV, or clear the history after confirming.
- The backend also writes one JSON line per sign-in, sign-out and prediction to standard output (username, time, emotion and confidence). Vercel shows these in its function logs. Audio is never logged.

## Inference Artifacts

The repository tracks the frozen inference bundle in `ml/artifacts/inference/`, and `manifest.json` records the SHA-256 of each file:

- `cnn_reduced_regularization.onnx`: the CNN as float32 ONNX (opset 17), used at runtime.
- `logmel_filterbank.npz`: the Slaney mel filterbank and Hann window, precomputed with librosa.
- `normalization.npz`: training-only per-band mean and standard deviation.
- `manifest.json`: hashes and identities for all of the above.
- `cnn_reduced_regularization.keras`: the original TensorFlow model, kept for reference and for regenerating the ONNX file. It is not loaded at runtime.

The ONNX runtime verifies the model hash before loading it, and the API returns `503` if an artifact is missing or invalid.

## Training and ML Development (TensorFlow/librosa)

Training code still uses the full ML environment. Install it only when you need to train or regenerate artifacts:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements\ml.txt
.\.venv\Scripts\python.exe ml\src\verify_ml_environment.py
```

The original TensorFlow inference, `ml/src/predict_audio.py`, is kept as the reference implementation. Use `ml/src/generate_golden_reference.py` to regenerate the golden reference, and `ml/src/export_inference_onnx.py` to regenerate the ONNX model. `ml/src/build_logmel_filterbank.py` rebuilds the filterbank artifact.

Official dataset source and the speaker-independent split strategy are documented in [docs/dataset-plan.md](docs/dataset-plan.md). The raw RAVDESS audio is git-ignored and must be downloaded separately.

## Frontend Recording

The browser microphone workflow requests permission only after selecting the Record tab and clicking **Start recording**. It captures up to 60 seconds, requires at least one second, creates an in-memory mono PCM-16 WAV, and submits it through the same prediction endpoint when **Analyse recording** is selected. A recording that would be over 4 MiB at the browser's sample rate is resampled to 16 kHz first, the same as uploads. The model analyses one 3.5-second window of the recording, so a longer recording does not add more analysed speech unless windowing is enabled (`SER_WINDOWING=1`).

The microphone is requested with echo cancellation, noise suppression and automatic gain control **turned off**. Those browser defaults change the loudness and pitch cues the model relies on. Browsers may still ignore constraints they do not support.

Empty, non-finite, silent and effectively silent captures are rejected locally before upload. The recording is written at the browser's sample rate, and the backend resamples it to 16 kHz with the same soxr method used in training.

## Proposed System Workflow

1. Collect and organize speech data using the RAVDESS dataset.
2. Preprocess audio and extract relevant speech features.
3. Train and evaluate a baseline SVM model.
4. Train and evaluate a primary CNN model for emotion classification.
5. Serve predictions through a FastAPI backend.
6. Provide voice recording and audio-file upload through a React and TypeScript frontend.
7. Return predicted emotion labels with confidence scores.

## Initial Technical Choices

- Initial emotion classes: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- Dataset: RAVDESS
- Baseline model: SVM
- Primary model: CNN
- Backend: FastAPI
- Frontend: React with TypeScript

These are initial technical decisions and may be refined after experimentation.

## Model Limitations and Dataset Attribution

The frozen selected CNN achieved `46.6667%` accuracy on the final held-out RAVDESS test actors. Natural microphone speech may be less reliable because of accent, environment, equipment, background noise, and dataset differences. Predictions are estimates, not guaranteed emotion assessments.

This project uses the Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS), created by Steven R. Livingstone and Frank A. Russo. Cite: Livingstone, S. R., & Russo, F. A. (2018), *PLOS ONE*, 13(5), e0196391, https://doi.org/10.1371/journal.pone.0196391. RAVDESS is available under CC BY-NC-SA 4.0; attribution and non-commercial licence obligations should be reviewed before reuse. This note is not legal advice.

## Project Structure

```text
speech-emotion-recognition-system/
|-- api/index.py              Vercel entry point (exports the FastAPI app)
|-- backend/app/              FastAPI app, prediction adapter, response schemas
|-- frontend/                 React + Vite interface (separate Vercel project)
|-- ml/
|   |-- artifacts/inference/  frozen ONNX model, filterbank, normalization, manifest
|   |-- config/               preprocessing, feature and model configuration
|   |-- src/
|   |   |-- light_inference.py  TensorFlow-free inference (ONNX + numpy)
|   |   |-- light_features.py   numpy audio preprocessing and Log-Mel
|   |   `-- ...               training, verification and reference scripts
|   |-- tests/                parity and ML unit tests, golden reference
|   `-- data/, notebooks/, metadata/, reports/, models/   (training data and outputs)
|-- docs/                     dataset plan, preprocessing plan, results, deployment notes
|-- requirements/
|   |-- runtime.txt           slim inference runtime (local and Vercel)
|   |-- runtime-lock.txt      exact resolved runtime versions
|   `-- ml.txt                full training environment
|-- requirements.txt          Vercel build: same packages as requirements/runtime.txt
|-- vercel.json               backend function duration and bundle exclusions
|-- Procfile                  Linux process start command
`-- README.md
```

## Current Status

The frozen reduced-regularization/no-dropout CNN is packaged as ONNX for CPU inference, with the training-only normalization statistics and the preprocessing filterbank. The FastAPI API supports health and WAV prediction endpoints, and the React interface supports WAV upload and browser microphone recording. Raw RAVDESS audio remains ignored and unchanged.

Model selection used actors 01-16 for training and 17-20 for validation. The selected CNN was evaluated once on held-out actors 21-24, achieving `46.6667%` test accuracy and `0.419553` macro F1. No post-test tuning, model selection, or alternative-model test evaluation was performed. The deployment changes did not retrain, retune or re-evaluate the model.

## Emotion Labels and Model Switches

The app predicts **five emotions** by default: neutral (including calm), happy, sad, angry and surprised. The model is a frozen Wav2Vec2-base encoder with a logistic-regression classifier trained on RAVDESS and CREMA-D (see `docs/model-results.md`).

| Environment variable | Default | Purpose |
|---|---|---|
| `SER_MODEL` | `wav2vec2` | `cnn` switches back to the previous eight-label CNN. |
| `SER_LABEL_SET` | `5` | `8` switches back to the previous eight-label Wav2Vec2 classifier. |
| `SER_WINDOWING` | `0` | `1` averages over 3.5 s windows for longer speech (not enabled by default). |

`GET /api/v1/labels` returns the labels the active model predicts. `POST /api/v1/predict` returns `probabilities` keyed by those labels, in the same order.

The CREMA-D data and your own recordings (`recordings/`) are git-ignored and are never committed.
