# ============================================================
# utils/translator.py
# Multi-language translation utility.
# Translates disease names, symptoms, and treatment advice.
# ============================================================

from loguru import logger

try:
    from deep_translator import GoogleTranslator
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False
    logger.warning("deep-translator not installed. Translation disabled.")


# Supported language codes
SUPPORTED_LANGUAGES = {
    "English":  "en",
    "Urdu":     "ur",
    "Hindi":    "hi",
    "Arabic":   "ar",
    "Spanish":  "es",
    "French":   "fr",
    "Chinese":  "zh-cn",
    "Swahili":  "sw",
}

# Cache to avoid translating the same text twice
_translation_cache: dict = {}


def translate_text(text: str, target_language_code: str) -> str:
    """
    Translate a string to the target language.

    Args:
        text: The text to translate.
        target_language_code: ISO code like 'ur', 'hi', 'ar', etc.

    Returns:
        Translated string, or original text if translation fails.
    """
    # No translation needed for English
    if target_language_code == "en" or not text.strip():
        return text

    # Check cache first
    cache_key = f"{target_language_code}::{text[:50]}"
    if cache_key in _translation_cache:
        return _translation_cache[cache_key]

    if not TRANSLATION_AVAILABLE:
        return text

    try:
        translated = GoogleTranslator(
            source="auto",
            target=target_language_code
        ).translate(text)

        # Cache the result
        _translation_cache[cache_key] = translated
        return translated

    except Exception as e:
        logger.warning(f"Translation failed for '{text[:30]}...': {e}")
        return text  # Graceful fallback to English


def translate_disease_info(disease_info: dict, target_language_code: str) -> dict:
    """
    Translate a full disease_info dictionary to the target language.
    Preserves all keys; only translates string values and lists of strings.

    Args:
        disease_info: Dictionary from disease_knowledge_base.py
        target_language_code: Target ISO language code.

    Returns:
        Translated copy of the disease_info dictionary.
    """
    if target_language_code == "en":
        return disease_info  # No translation needed

    translated = {}

    for key, value in disease_info.items():
        if isinstance(value, str):
            # Translate string fields
            translated[key] = translate_text(value, target_language_code)

        elif isinstance(value, list):
            # Translate each item in a list
            translated[key] = [
                translate_text(item, target_language_code)
                if isinstance(item, str) else item
                for item in value
            ]

        else:
            # Keep non-string values as-is (numbers, booleans, etc.)
            translated[key] = value

    return translated


def get_language_name(code: str) -> str:
    """Get the display name for a language code."""
    reverse_map = {v: k for k, v in SUPPORTED_LANGUAGES.items()}
    return reverse_map.get(code, code.upper())
