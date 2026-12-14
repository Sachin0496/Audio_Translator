from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.constants import MY_MEMORY_LANGUAGES_TO_CODES
from deep_translator.exceptions import TooManyRequests
from concurrent.futures import ThreadPoolExecutor
import time
from .config import (
    MAX_PARALLEL_TRANSLATION,
    TRANSLATION_RETRY_COUNT,
    TRANSLATION_RETRY_DELAY,
)

_TRANSLATION_EXECUTOR = ThreadPoolExecutor(max_workers=MAX_PARALLEL_TRANSLATION)
_MYMEMORY_LANGUAGE_CODES = {}
for _locale_code in MY_MEMORY_LANGUAGES_TO_CODES.values():
    _MYMEMORY_LANGUAGE_CODES.setdefault(_locale_code.split("-", 1)[0], _locale_code)


def _translate_with_mymemory(text, source_lang, target_lang, cause):
    source_code = _MYMEMORY_LANGUAGE_CODES.get(source_lang)
    target_code = _MYMEMORY_LANGUAGE_CODES.get(target_lang)
    if not source_code or not target_code:
        raise RuntimeError(
            f"Translation to {target_lang} failed and no fallback is available "
            f"for source language {source_lang}"
        ) from cause

    try:
        translated = MyMemoryTranslator(
            source=source_code,
            target=target_code,
        ).translate(text)
    except Exception as fallback_error:
        raise RuntimeError(
            f"Translation to {target_lang} failed with both providers"
        ) from fallback_error

    if not translated or not translated.strip():
        raise RuntimeError(
            f"Fallback translation to {target_lang} returned empty text"
        ) from cause
    if source_lang != target_lang and translated.strip() == text.strip():
        raise RuntimeError(
            f"Fallback translation to {target_lang} returned unchanged source text"
        ) from cause
    return translated


def translate_with_retry(
    text,
    target_lang,
    max_retries=TRANSLATION_RETRY_COUNT,
    source_lang="auto",
):
    """
    Translates text with exponential backoff retry logic.
    Handles rate limiting and transient errors gracefully.
    """
    if not text:
        return ""
    if max_retries < 1:
        raise ValueError("max_retries must be at least one")
    if source_lang == target_lang:
        return text
    
    for attempt in range(max_retries):
        try:
            translator = GoogleTranslator(source="auto", target=target_lang)
            translated = translator.translate(text)
            if translated and translated.strip() != text.strip():
                return translated
            return _translate_with_mymemory(
                text,
                source_lang,
                target_lang,
                RuntimeError("Translation provider returned unchanged source text"),
            )
        except Exception as e:
            if isinstance(e, TooManyRequests) or "too many requests" in str(e).casefold():
                return _translate_with_mymemory(text, source_lang, target_lang, e)
            if attempt < max_retries - 1:
                wait_time = TRANSLATION_RETRY_DELAY * (2 ** attempt)  # Exponential backoff
                print(f"Translation attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                return _translate_with_mymemory(text, source_lang, target_lang, e)

def translate_full_text(text, target_lang="ta"):
    """
    Translates the entire text while preserving global context.
    Uses retry logic for robustness.
    """
    return translate_with_retry(text, target_lang)

def translate_segments_in_context(segments, target_lang="ta", source_lang="auto"):
    """
    Translate segments concurrently while preserving their order.
    Instrumental markers are passed through without a translation request.
    """
    def translate_segment(item):
        index, segment = item
        text = segment["text"]

        if text.lower().startswith("[") and text.lower().endswith("]"):
            return {**segment, "translated_text": text}

        translated_text = translate_with_retry(
            text, target_lang, source_lang=source_lang
        )
        print(f"Translated segment {index + 1}/{len(segments)}")
        return {**segment, "translated_text": translated_text}

    return list(_TRANSLATION_EXECUTOR.map(translate_segment, enumerate(segments)))

def optimize_for_speech(text):
    """
    Director-Level Text Optimization:
    - Simplifies complex punctuation
    - Removes problematic characters for TTS
    - Adds natural pauses using punctuation
    """
    if not text:
        return ""
    
    # Remove problematic characters
    text = text.replace(" (", ", ").replace(")", "")
    text = text.replace("  ", " ")  # Remove double spaces
    
    # Remove URLs and special symbols that cause TTS issues
    import re
    text = re.sub(r'http\S+|www\.\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[#@]', '', text)
    
    text = text.strip()
    return text
