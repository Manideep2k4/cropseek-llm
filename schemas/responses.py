"""
schemas/responses.py — Unified response schemas
"""

from typing import Any, List, Optional
from pydantic import BaseModel


# ─────────────────────────────────────────────
# Shared base response
# ─────────────────────────────────────────────

class BaseResponse(BaseModel):
    success: bool = True
    type: str
    explanation: Optional[str] = None
    next_action: Optional[str] = None


class UncertaintyInfo(BaseModel):
    score: Optional[float] = None
    confidence: Optional[str] = None


# ─────────────────────────────────────────────
# Crop
# ─────────────────────────────────────────────

class CropRanking(BaseModel):
    crop: str
    composite_score: float
    ml_probability: float
    seasonal_score: float
    weather_score: float


class CropResponse(BaseResponse):
    type: str = "crop_recommendation"
    primary_crop: Optional[str] = None
    primary_recommendation: str
    confidence: Optional[str] = None
    uncertainty_score: Optional[float] = None
    uncertainty: UncertaintyInfo
    season: str
    top_recommendations: Optional[List[
        CropRanking
    ]] = None
    rankings: Optional[List[
        CropRanking
    ]] = None
    raw: Optional[dict] = None


# ─────────────────────────────────────────────
# Fertilizer
# ─────────────────────────────────────────────

class FertilizerOption(BaseModel):
    fertilizer: str
    probability: float


class FertilizerResponse(BaseResponse):
    type: str = (
        "fertilizer_recommendation"
    )

    primary_fertilizer: str
    confidence: float
    rule_applied: bool

    top_recommendations: List[
        FertilizerOption
    ]

    input_summary: dict

    raw: Optional[dict] = None


# ─────────────────────────────────────────────
# Disease
# ─────────────────────────────────────────────

class DiseaseAlternative(BaseModel):
    disease: str
    confidence: float


class DiseaseResponse(BaseResponse):
    type: str = "disease_detection"

    primary_disease: str
    crop: str
    confidence: float

    confidence_level: str

    is_healthy: bool
    severity: str

    diagnosis_explanation: str

    top_3: Optional[List[
        DiseaseAlternative
    ]] = None

    top_recommendations: List[
        DiseaseAlternative
    ]

    treatment_recommendations: List[
        str
    ]

    raw: Optional[dict] = None


# ─────────────────────────────────────────────
# Chat
# ─────────────────────────────────────────────

class ChatResponse(BaseModel):
    success: bool = True
    session_id: Optional[str]

    intent: str
    tool_used: str

    explanation: str
    next_action: str

    result: Any

    llm_mode: Optional[str] = None


# ─────────────────────────────────────────────
# Error
# ─────────────────────────────────────────────

class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None
    type: Optional[str] = None