"""
tools/weather_tool.py
Weather tool wrapper
"""

import logging
from services.weather_service import weather_service

logger = logging.getLogger(__name__)

WEATHER_TOOL_SCHEMA = {
    "name": "get_weather",
    "description": (
        "Fetch current weather using city name. "
        "Use when user asks for weather or gives location."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name"
            }
        },
        "required": ["city"]
    }
}


def weather_tool(params: dict) -> dict:
    try:
        city = params.get("city")

        if not city:
            return {
                "success": False,
                "error": "City required"
            }

        return weather_service.get_weather(city)

    except Exception as e:
        logger.exception("weather_tool failed")

        return {
            "success": False,
            "error": str(e)
        }