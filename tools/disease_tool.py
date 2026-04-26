"""
tools/disease_tool.py — Plant disease detection tool wrapper
"""

import os
import logging
from core.disease_detector import DiseaseDetector

logger = logging.getLogger(__name__)

# Singleton detector instance
_detector = None

# Absolute default model path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pth")


def _get_detector() -> DiseaseDetector:
    """
    Lazy-load the disease detector model only once.
    """
    global _detector

    if _detector is None:
        model_path = os.getenv(
            "DISEASE_MODEL_PATH",
            DEFAULT_MODEL_PATH
        )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Disease model not found at '{model_path}'. "
                "Train or download model.pth first."
            )

        _detector = DiseaseDetector(model_path=model_path)

        logger.info(
            f"✅ Disease model loaded from {model_path}"
        )

    return _detector


# ─────────────────────────────────────────────────────────────
# Tool schema (LLM function-calling compatible)
# ─────────────────────────────────────────────────────────────

DISEASE_TOOL_SCHEMA = {
    "name": "detect_disease",
    "description": (
        "Detect plant disease from a plant leaf image. "
        "Accepts either an image file path or a base64 encoded image. "
        "Use this when user uploads plant images or asks about "
        "disease symptoms, infections, spots, blight, mildew, etc."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": (
                    "Absolute or relative path to image file"
                ),
            },
            "image_base64": {
                "type": "string",
                "description": (
                    "Base64 encoded image string"
                ),
            },
        },
        "required": [],
    },
}


# ─────────────────────────────────────────────────────────────
# Main tool function
# ─────────────────────────────────────────────────────────────

def disease_tool(params: dict) -> dict:
    """
    Execute plant disease detection.

    Expected params:
    {
        "image_path": "...",
    }

    OR

    {
        "image_base64": "..."
    }
    """

    try:
        detector = _get_detector()

        image_path = params.get("image_path")
        image_base64 = params.get("image_base64")

        # No input provided
        if not image_path and not image_base64:
            return {
                "type": "disease_detection",
                "success": False,
                "error": (
                    "Provide either 'image_path' "
                    "or 'image_base64'."
                ),
            }

        # Both provided (invalid)
        if image_path and image_base64:
            return {
                "type": "disease_detection",
                "success": False,
                "error": (
                    "Provide only one of "
                    "'image_path' or 'image_base64'."
                ),
            }

        # Path mode
        if image_path:

            if not os.path.exists(image_path):
                return {
                    "type": "disease_detection",
                    "success": False,
                    "error": (
                        f"Image file not found at "
                        f"'{image_path}'."
                    ),
                }

            result = detector.predict_from_image_path(
                image_path
            )

        # Base64 mode
        else:
            result = detector.predict_from_base64(
                image_base64
            )

        # Preserve detector response exactly
        return result

    except Exception as e:
        logger.exception(
            "disease_tool execution failed"
        )

        return {
            "type": "disease_detection",
            "success": False,
            "error": str(e),
        }