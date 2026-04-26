"""
schemas/requests.py — Request validation models
"""

import datetime
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────
# Crop Recommendation
# ─────────────────────────────────────────────

class CropRequest(BaseModel):
    N: float = Field(..., ge=0, le=300)
    P: float = Field(..., ge=0, le=300)
    K: float = Field(..., ge=0, le=300)
    location: Optional[str] = None

    temperature: float = Field(
        ...,
        ge=-10,
        le=60
    )

    humidity: float = Field(
        ...,
        ge=0,
        le=100
    )

    ph: float = Field(
        ...,
        ge=0,
        le=14
    )

    rainfall: float = Field(
        ...,
        ge=0,
        le=1000
    )

    month: Optional[int] = Field(
        default=None,
        ge=1,
        le=12
    )

    top_n: int = Field(
        default=5,
        ge=1,
        le=10
    )

    @field_validator(
        "month",
        mode="before"
    )
    @classmethod
    def default_month(cls, v):
        if v is None:
            return datetime.datetime.now().month
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "N": 90,
                "P": 42,
                "K": 43,
                "temperature": 28,
                "humidity": 82,
                "ph": 6.5,
                "rainfall": 202,
                "month": 7
            }
        }
    }


# ─────────────────────────────────────────────
# Fertilizer Recommendation
# ─────────────────────────────────────────────

VALID_SOIL_TYPES = [
    "Black",
    "Clayey",
    "Loamy",
    "Red",
    "Sandy"
]


class FertilizerRequest(BaseModel):
    temperature: float = Field(
        ...,
        ge=0,
        le=60
    )

    humidity: float = Field(
        ...,
        ge=0,
        le=100
    )

    moisture: float = Field(
        ...,
        ge=0,
        le=100
    )

    nitrogen: float = Field(
        ...,
        ge=0,
        le=300
    )

    phosphorous: float = Field(
        ...,
        ge=0,
        le=300
    )

    potassium: float = Field(
        ...,
        ge=0,
        le=300
    )

    soil_type: str = Field(...)

    crop_type: str = Field(
        ...,
        min_length=2
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )

    @field_validator("soil_type")
    @classmethod
    def validate_soil(cls, v):
        normalized = v.strip().title()

        if normalized not in VALID_SOIL_TYPES:
            raise ValueError(
                f"Soil type must be one of "
                f"{VALID_SOIL_TYPES}"
            )

        return normalized

    @field_validator("crop_type")
    @classmethod
    def validate_crop(cls, v):
        return v.strip().title()

    model_config = {
        "json_schema_extra": {
            "example": {
                "temperature": 28,
                "humidity": 65,
                "moisture": 40,
                "nitrogen": 37,
                "phosphorous": 0,
                "potassium": 0,
                "soil_type": "Sandy",
                "crop_type": "Maize",
                "top_k": 3
            }
        }
    }


# ─────────────────────────────────────────────
# Chat
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=1000
    )

    session_id: Optional[str] = Field(
        default=None
    )

    parameters: Optional[
        dict[str, object]
    ] = Field(
        default=None
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": (
                    "My soil has N=90, P=42, "
                    "K=43. What should I plant?"
                ),
                "session_id": "user-123"
            }
        }
    }