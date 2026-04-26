"""
tools/fertilizer_tool.py — Fertilizer recommendation tool wrapper
"""

import logging
from core.fertilizer_rec import (
    load_model,
    predict,
    predict_from_crop_name,
)

logger = logging.getLogger(__name__)

# Singleton model cache
_model = None
_encoders = None
_feature_names = None


def _get_model():
    """
    Lazy-load fertilizer model once.
    """
    global _model, _encoders, _feature_names

    if _model is None:
        _model, _encoders, _feature_names = load_model()

        logger.info(
            "✅ Fertilizer model loaded."
        )

    return _model, _encoders, _feature_names


# ─────────────────────────────────────────────────────────────
# Tool schema
# ─────────────────────────────────────────────────────────────

FERTILIZER_TOOL_SCHEMA = {
    "name": "recommend_fertilizer",
    "description": (
        "Recommend fertilizer based on soil nutrients "
        "(NPK), crop type, soil type, temperature, "
        "humidity, and moisture."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "temperature": {
                "type": "number"
            },
            "humidity": {
                "type": "number"
            },
            "moisture": {
                "type": "number"
            },
            "nitrogen": {
                "type": "number"
            },
            "phosphorous": {
                "type": "number"
            },
            "potassium": {
                "type": "number"
            },
            "soil_type": {
                "type": "string",
                "enum": [
                    "Black",
                    "Clayey",
                    "Loamy",
                    "Red",
                    "Sandy"
                ]
            },
            "crop_type": {
                "type": "string"
            },
            "top_k": {
                "type": "integer"
            },
        },
        "required": [
            "nitrogen",
            "phosphorous",
            "potassium",
            "soil_type",
            "crop_type"
        ],
    },
}


# ─────────────────────────────────────────────────────────────
# Main fertilizer tool
# ─────────────────────────────────────────────────────────────

def fertilizer_tool(params: dict) -> dict:
    """
    Full fertilizer recommendation tool.
    """

    try:
        model, encoders, feature_names = _get_model()

        temperature = float(
            params.get("temperature", 25.0)
        )

        humidity = float(
            params.get("humidity", 60.0)
        )

        moisture = float(
            params.get("moisture", 50.0)
        )

        nitrogen = float(
            params.get("nitrogen", 80.0)
        )

        phosphorous = float(
            params.get("phosphorous", 40.0)
        )

        potassium = float(
            params.get("potassium", 40.0)
        )

        soil_type = str(
            params.get("soil_type", "Loamy")
        )

        crop_type = str(
            params.get("crop_type", "Wheat")
        )

        top_k = int(
            params.get("top_k", 3)
        )

        # Validate top_k
        if top_k < 1 or top_k > 10:
            return {
                "type": "fertilizer_recommendation",
                "success": False,
                "error": "top_k must be between 1 and 10."
            }

        result = predict(
            model,
            encoders,
            feature_names,
            temperature=temperature,
            humidity=humidity,
            moisture=moisture,
            nitrogen=nitrogen,
            phosphorous=phosphorous,
            potassium=potassium,
            soil_type=soil_type,
            crop_type=crop_type,
            top_k=top_k,
        )

        # Preserve original prediction result
        return result

    except Exception as e:
        logger.exception(
            "fertilizer_tool failed"
        )

        return {
            "type": "fertilizer_recommendation",
            "success": False,
            "error": str(e),
        }


# ─────────────────────────────────────────────────────────────
# Crop-only fertilizer helper
# ─────────────────────────────────────────────────────────────

def fertilizer_tool_by_crop(params: dict) -> dict:
    """
    Fertilizer recommendation using crop defaults.
    """

    try:
        model, encoders, feature_names = _get_model()

        crop_name = str(
            params.get("crop_type", "Wheat")
        )

        soil_type = str(
            params.get("soil_type", "Loamy")
        )

        if not crop_name.strip():
            return {
                "type": "fertilizer_recommendation",
                "success": False,
                "error": "crop_type is required."
            }

        result = predict_from_crop_name(
            model,
            encoders,
            feature_names,
            crop_name=crop_name,
            soil_type=soil_type,
        )

        # Preserve original result
        return result

    except Exception as e:
        logger.exception(
            "fertilizer_tool_by_crop failed"
        )

        return {
            "type": "fertilizer_recommendation",
            "success": False,
            "error": str(e),
        }