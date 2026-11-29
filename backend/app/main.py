"""FastAPI application foundation without model-loading side effects."""

from __future__ import annotations

import os
import tempfile
import wave
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ValidationError

from . import audit
from .auth import InvalidTokenError, check_credentials, create_token, load_auth_config, verify_token
from .prediction_service import (
    PredictionArtifactsUnavailableError,
    PredictionFunction,
    PredictionInputUnavailableError,
    predict_audio,
)
from .schemas import LabelsResponse, LoginRequest, LoginResponse, PredictionResponse


API_TITLE = "Speech Emotion Recognition API"
API_VERSION = "0.1.0"
DEFAULT_ALLOWED_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
DEFAULT_MAX_AUDIO_BYTES = 4 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 64 * 1024


class HealthResponse(BaseModel):
    """Stable response returned by the service readiness probe."""

    status: str
    service: str
    version: str


def get_allowed_origins() -> list[str]:
    """Read a validated CORS allowlist with development-only local defaults."""
    configured = os.environ.get("ALLOWED_ORIGINS") or os.environ.get("SER_ALLOWED_ORIGINS", "")
    origins = [origin.strip().rstrip("/") for origin in configured.split(",") if origin.strip()]
    if not origins:
        return [] if os.environ.get("SER_ENVIRONMENT", "development").lower() == "production" else list(DEFAULT_ALLOWED_ORIGINS)
    for origin in origins:
        parsed = urlparse(origin)
        if (
            origin == "*"
            or parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.path not in {"", "/"}
            or parsed.params
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError("ALLOWED_ORIGINS must contain comma-separated http(s) origins without paths or credentials.")
    return origins


def get_max_audio_bytes() -> int:
    """Read a positive request-size limit, retaining the safe default on bad input."""
    try:
        configured = int(os.environ.get("SER_MAX_AUDIO_BYTES", str(DEFAULT_MAX_AUDIO_BYTES)))
    except ValueError:
        return DEFAULT_MAX_AUDIO_BYTES
    return configured if configured > 0 else DEFAULT_MAX_AUDIO_BYTES


def get_prediction_function() -> PredictionFunction:
    """Expose the real predictor as an overrideable dependency for API tests."""
    return predict_audio


def _is_riff_wave_header(header: bytes) -> bool:
    return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def _validate_wav_container(path: Path) -> None:
    """Reject malformed RIFF/WAVE containers before invoking the ML pipeline."""
    try:
        with wave.open(str(path), "rb") as recording:
            if recording.getnframes() <= 0:
                raise wave.Error("WAV file contains no audio frames")
    except (EOFError, OSError, wave.Error) as error:
        raise PredictionInputUnavailableError("The uploaded WAV is malformed or unreadable.") from error


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def require_user(request: Request, authorization: Annotated[str | None, Header()] = None) -> str:
    """Return the authenticated username, or respond 401 for a missing, invalid or expired token."""
    token = _bearer_token(authorization)
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Sign in to use this feature.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if token is None:
        raise unauthorized
    try:
        return verify_token(token, request.app.state.auth_config.secret)
    except InvalidTokenError:
        raise unauthorized from None


def _check_model_configuration() -> None:
    """Fail at start-up, with the reason in the logs, if SER_MODEL, SER_LABEL_SET or the model files are wrong."""
    from . import prediction_service

    model = prediction_service.selected_model()
    if model == "wav2vec2":
        from ml.src import wav2vec2_inference

        wav2vec2_inference.check_artifacts_present()
    else:
        if os.environ.get("SER_LABEL_SET", "").strip() not in ("", "8"):
            raise RuntimeError("SER_MODEL=cnn predicts 8 emotions only; unset SER_LABEL_SET or set it to 8.")


def create_app() -> FastAPI:
    """Create the API without importing TensorFlow or the selected CNN model."""
    application = FastAPI(title=API_TITLE, version=API_VERSION)
    # Fails fast with a clear message if production auth settings are missing.
    application.state.auth_config = load_auth_config()
    _check_model_configuration()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.get("/api/v1/labels", response_model=LabelsResponse, tags=["health"])
    def labels() -> LabelsResponse:
        """The emotions the active model predicts, in label order (public)."""
        from . import prediction_service

        return LabelsResponse(**prediction_service.active_labels())

    @application.get("/api/v1/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            service="speech-emotion-recognition-api",
            version=API_VERSION,
        )

    @application.post("/api/v1/login", response_model=LoginResponse, tags=["auth"])
    def login(payload: LoginRequest, request: Request) -> LoginResponse:
        """Exchange the demo username and password for an 8-hour bearer token."""
        config = request.app.state.auth_config
        if not check_credentials(payload.username, payload.password, config):
            audit.log_event("login", outcome="failure", username=payload.username)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token, expires_at = create_token(config.username, config.secret)
        audit.log_event("login", outcome="success", username=config.username)
        return LoginResponse(token=token, token_type="bearer", expires_at=expires_at, username=config.username)

    @application.post("/api/v1/logout", response_class=Response, status_code=status.HTTP_204_NO_CONTENT, tags=["auth"])
    def logout(username: Annotated[str, Depends(require_user)]) -> Response:
        """Record a logout event. Tokens are stateless, so the client also discards its copy."""
        audit.log_event("logout", username=username)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @application.post("/api/v1/predict", response_model=PredictionResponse, tags=["prediction"])
    async def predict(
        file: Annotated[UploadFile | None, File()] = None,
        predictor: PredictionFunction = Depends(get_prediction_function),
        username: str = Depends(require_user),
    ) -> PredictionResponse:
        """Stream one WAV upload through the frozen CPU prediction pipeline."""
        if file is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="An audio file is required.")

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
                total_bytes = 0
                header = bytearray()
                while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > get_max_audio_bytes():
                        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Audio upload exceeds the size limit.")
                    if len(header) < 12:
                        header.extend(chunk[: 12 - len(header)])
                    temporary_file.write(chunk)

            if total_bytes == 0:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Audio upload is empty.")
            if not _is_riff_wave_header(bytes(header)):
                raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Only RIFF/WAVE audio is supported.")

            _validate_wav_container(temporary_path)
            result = await run_in_threadpool(predictor, temporary_path)
            try:
                validated = PredictionResponse.model_validate(result)
            except ValidationError as error:
                raise RuntimeError("The prediction service returned an invalid result.") from error
            audit.log_event("prediction", username=username, emotion=validated.emotion, confidence=validated.confidence)
            return validated
        except HTTPException:
            raise
        except PredictionInputUnavailableError:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The WAV audio could not be processed.") from None
        except PredictionArtifactsUnavailableError:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Prediction service is unavailable.") from None
        except Exception:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Prediction failed unexpectedly.") from None
        finally:
            await file.close()
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    return application


app = create_app()
