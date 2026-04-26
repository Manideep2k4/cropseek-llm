"""
routes/disease.py — Plant disease detection endpoint
Accepts multipart image upload OR base64 JSON body.
"""
import os
import uuid
import logging
import aiofiles
from fastapi import APIRouter, UploadFile, File, HTTPException, Body
from fastapi.responses import JSONResponse
from tools.disease_tool import disease_tool
from llm.llm_engine import generate_explanation, suggest_next_action

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Disease Detection"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_FILE_SIZE_MB = 10
TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)


def _validate_image_extension(filename: str):
    ext = os.path.splitext(filename)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )
    return ext


def _clean_disease_label(label: str):
    if not isinstance(label, str):
        return label
    return label.replace("___", " - ").replace("_", " ")


def _normalize_disease_alternatives(raw_alternatives: list):
    normalized = []
    for alt in raw_alternatives:
        disease_name = alt.get("disease") or alt.get("class") or "unknown"
        normalized.append({
            "disease": _clean_disease_label(disease_name),
            "confidence": alt.get("confidence", 0.0),
        })
    return normalized


@router.post(
    "/disease",
    summary="Detect plant disease from a leaf image (file upload)",
    response_description="Disease name, confidence, severity, and treatment recommendations",
)
async def detect_disease_upload(file: UploadFile = File(...)):
    """
    **Input:** Multipart image file (JPG/PNG/WEBP, max 10 MB)

    **Returns:** Disease classification, confidence score, severity, and treatment plan.

    Supports 38 disease classes across Apple, Corn, Grape, Tomato, Potato, and more.
    """
    _validate_image_extension(file.filename)

    # Check file size
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max allowed: {MAX_FILE_SIZE_MB} MB.",
        )

    # Save to temp file
    temp_filename = f"{TEMP_DIR}/{uuid.uuid4().hex}{os.path.splitext(file.filename)[-1]}"
    try:
        async with aiofiles.open(temp_filename, "wb") as f:
            await f.write(contents)

        result = disease_tool({"image_path": temp_filename})

        if not result.get("success", True):
            raise HTTPException(
                status_code=500,
                detail=result.get("error", "Disease detection failed"),
            )

        explanation = generate_explanation("detect_disease", result)
        next_action = suggest_next_action("detect_disease", result)

        raw_alternatives = result.get("top_3", result.get("top_recommendations", []))
        top_recommendations = _normalize_disease_alternatives(raw_alternatives)

        return {
            "success": True,
            "tool": "disease_detection",
            "explanation": explanation,
            "next_action": next_action,
            "primary_disease": _clean_disease_label(result.get("primary_disease")),
            "crop": result.get("crop"),
            "confidence": result.get("confidence"),
            "is_healthy": result.get("is_healthy"),
            "severity": result.get("severity"),
            "top_3": top_recommendations,
            "top_recommendations": top_recommendations,
            "raw": result,
        }

    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)


@router.post(
    "/disease/base64",
    summary="Detect plant disease from a base64-encoded image",
)
def detect_disease_base64(payload: dict = Body(...)):
    """
    **Input:** JSON body with `image_base64` field (base64-encoded image string)

    Useful for mobile apps and web clients that encode images client-side.
    """
    image_base64 = payload.get("image_base64")
    if not image_base64:
        raise HTTPException(status_code=422, detail="Field 'image_base64' is required.")

    result = disease_tool({"image_base64": image_base64})

    if not result.get("success", True):
        raise HTTPException(
            status_code=500,
            detail=result.get("error", "Disease detection failed"),
        )

    explanation = generate_explanation("detect_disease", result)
    next_action = suggest_next_action("detect_disease", result)

    raw_alternatives = result.get("top_3", result.get("top_recommendations", []))
    top_recommendations = _normalize_disease_alternatives(raw_alternatives)

    return {
        "success": True,
        "tool": "disease_detection",
        "explanation": explanation,
        "next_action": next_action,
        "primary_disease": _clean_disease_label(result.get("primary_disease")),
        "crop": result.get("crop"),
        "confidence": result.get("confidence"),
        "is_healthy": result.get("is_healthy"),
        "severity": result.get("severity"),
        "top_3": top_recommendations,
        "top_recommendations": top_recommendations,
        "raw": result,
    }