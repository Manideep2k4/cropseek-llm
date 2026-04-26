"""
tools/crop_tool.py — Crop recommendation tool wrapper
Loads the crop model once and reuses it.
"""

import os
import logging
from core.Crop_recommender import CropRecommender

logger = logging.getLogger(__name__)

# Singleton model instance
_model = None

# Absolute model path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "crop_model.pkl"
)

DEFAULT_EXT_MODEL_DATA = os.path.join(
    BASE_DIR,
    "data",
    "synthetic_102_crop_dataset.csv"
)


def _get_model() -> CropRecommender:
    """
    Lazy-load crop recommender once.
    """
    global _model

    if _model is None:

        model_path = os.getenv(
            "CROP_MODEL_PATH",
            DEFAULT_MODEL_PATH
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Crop model not found at '{model_path}'. "
                "Run scripts/train_models.py first."
            )

        rec = CropRecommender()
        rec.load(model_path)

        # Load extended fallback model if dataset exists
        if os.path.exists(DEFAULT_EXT_MODEL_DATA):
            rec.fit_extended(DEFAULT_EXT_MODEL_DATA)
            logger.info(
                f"✅ Extended crop model loaded from "
                f"{DEFAULT_EXT_MODEL_DATA}"
            )

        _model = rec

        logger.info(
            f"✅ Crop model loaded from {model_path}"
        )

    return _model


# ─────────────────────────────────────────────────────────────
# Tool schema (LLM function-calling compatible)
# ─────────────────────────────────────────────────────────────

CROP_TOOL_SCHEMA = {
    "name": "recommend_crop",
    "description": (
        "Recommend the best crop based on soil nutrients "
        "(NPK), pH, temperature, humidity, rainfall, and month."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "N": {
                "type": "number",
                "description": "Nitrogen level (0–300)"
            },
            "P": {
                "type": "number",
                "description": "Phosphorus level (0–300)"
            },
            "K": {
                "type": "number",
                "description": "Potassium level (0–300)"
            },
            "temperature": {
                "type": "number",
                "description": "Temperature in Celsius"
            },
            "humidity": {
                "type": "number",
                "description": "Humidity percentage"
            },
            "ph": {
                "type": "number",
                "description": "Soil pH"
            },
            "rainfall": {
                "type": "number",
                "description": "Rainfall in mm"
            },
            "month": {
                "type": "integer",
                "description": "Month (1–12)"
            },
            "top_n": {
                "type": "integer",
                "description": "Top recommendations count"
            },
        },
        "required": [
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ],
    },
}


# ─────────────────────────────────────────────────────────────
# Main tool function
# ─────────────────────────────────────────────────────────────

def crop_tool(params: dict) -> dict:
    """
    Execute crop recommendation.
    Always returns structured output.
    """

    try:
        model = _get_model()

        N = float(params.get("N"))
        P = float(params.get("P"))
        K = float(params.get("K"))

        temperature = float(params.get("temperature"))
        humidity = float(params.get("humidity"))
        ph = float(params.get("ph"))
        rainfall = float(params.get("rainfall"))

        month = params.get("month")
        top_n = int(params.get("top_n", 5))

        # Validate top_n
        if top_n < 1 or top_n > 10:
            return {
                "type": "crop_recommendation",
                "success": False,
                "error": "top_n must be between 1 and 10."
            }

        # Validate month
        if month is not None:
            month = int(month)

            if month < 1 or month > 12:
                return {
                    "type": "crop_recommendation",
                    "success": False,
                    "error": "month must be between 1 and 12."
                }

        # Let model handle remaining validations
        result = model.recommend(
            N=N,
            P=P,
            K=K,
            temperature=temperature,
            humidity=humidity,
            ph=ph,
            rainfall=rainfall,
            month=month,
            top_n=top_n
        )

        # Preserve model output exactly
        return result

    except ValueError as e:
        logger.exception("crop_tool validation failed")

        return {
            "type": "crop_recommendation",
            "success": False,
            "error": str(e),
        }

    except Exception as e:
        logger.exception("crop_tool execution failed")

        return {
            "type": "crop_recommendation",
            "success": False,
            "error": str(e),
        }