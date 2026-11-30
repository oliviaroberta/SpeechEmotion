"""Public response schemas for the Speech Emotion Recognition API."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelIdentity(BaseModel):
    """Stable identifier for the frozen local inference model."""

    model_config = ConfigDict(extra="forbid")

    identifier: str = Field(min_length=1)
    version: str = Field(min_length=1)


class PredictionResponse(BaseModel):
    """Validated prediction for one recording. probabilities is keyed by the active label set, in label order."""

    model_config = ConfigDict(extra="forbid")

    emotion: str = Field(min_length=1)
    class_index: int = Field(ge=0, le=7)
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    uncertain: bool = False
    model: ModelIdentity

    @model_validator(mode="after")
    def _consistent(self) -> "PredictionResponse":
        labels = list(self.probabilities)
        if len(labels) not in (5, 8):
            raise ValueError("probabilities must cover the 5-class or the 8-class label set")
        if any(not (0.0 <= value <= 1.0) for value in self.probabilities.values()):
            raise ValueError("probabilities must be between 0 and 1")
        if abs(sum(self.probabilities.values()) - 1.0) > 1e-3:
            raise ValueError("probabilities must sum to one")
        if self.class_index >= len(labels) or labels[self.class_index] != self.emotion:
            raise ValueError("emotion and class_index must agree with the label order")
        if int(np.argmax(list(self.probabilities.values()))) != self.class_index:
            raise ValueError("class_index must be the most probable label")
        return self


class LabelsResponse(BaseModel):
    """The labels the active model predicts, in order."""

    labels: list[str]
    label_set: str
    model: str


class LoginRequest(BaseModel):
    """Demo sign-in credentials."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=1, max_length=200)


class LoginResponse(BaseModel):
    """Signed bearer token returned after a successful sign-in."""

    token: str = Field(min_length=1)
    token_type: str = "bearer"
    expires_at: int = Field(description="Unix time in seconds when the token expires.")
    username: str = Field(min_length=1)
