"""
LAYER 1: Language Detection
Idea borrowed from: Gemini's language-agnostic philosophy
Tool: langdetect (free, no API, runs locally)

Detects the language of an input text string.
Returns an ISO 639-1 language code (e.g. 'en', 'hi', 'ur', 'de').
Falls back to 'unknown' if detection fails.
"""

from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

# Make detection deterministic (same input always gives same output)
DetectorFactory.seed = 42

# Human-readable language names for display in the extension popup
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "ur": "Urdu",
    "ar": "Arabic",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "it": "Italian",
    "tr": "Turkish",
    "bn": "Bengali",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}


def detect_language(text: str) -> dict:
    """
    Detect the language of a text string.

    Args:
        text: Input text string (any language, any script)

    Returns:
        {
            "code": "hi",           # ISO 639-1 code
            "name": "Hindi",        # Human-readable name
            "is_english": False     # Whether normalization is needed
        }
    """
    if not text or len(text.strip()) < 5:
        # Too short to detect reliably — treat as English
        return {"code": "en", "name": "English", "is_english": True}

    try:
        code = detect(text)
        name = LANGUAGE_NAMES.get(code, code.upper())
        return {
            "code": code,
            "name": name,
            "is_english": code == "en"
        }
    except LangDetectException:
        return {"code": "unknown", "name": "Unknown", "is_english": True}
