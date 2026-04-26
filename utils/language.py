"""
utils/language.py
Language detection helpers
"""

from langdetect import detect


SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "ta": "Tamil",
    "kn": "Kannada"
}



def detect_language(text: str) -> str:
    """
    Detect user language
    """

    try:
        lang = detect(text)

        if lang in SUPPORTED_LANGUAGES:
            return lang

        return "en"

    except Exception:
        return "en"