from deep_translator import GoogleTranslator, MyMemoryTranslator
from deep_translator.constants import MY_MEMORY_LANGUAGES_TO_CODES
from deep_translator.exceptions import TooManyRequests
from concurrent.futures import ThreadPoolExecutor
import re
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

_URL_RE = re.compile(r"http\S+|www\.\S+")
_HASH_AT_RE = re.compile(r"[#@]")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")


def _is_marker_or_empty(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True
    if stripped.startswith("[") and stripped.endswith("]"):
        return True
    return not any(ch.isalnum() for ch in stripped)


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
                wait_time = TRANSLATION_RETRY_DELAY * (2 ** attempt)
                print(f"Translation attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                return _translate_with_mymemory(text, source_lang, target_lang, e)


def translate_full_text(text, target_lang="ta"):
    """Translates the entire text while preserving global context."""
    return translate_with_retry(text, target_lang)


def translate_segments_in_context(segments, target_lang="ta", source_lang="auto"):
    """
    Translate unique segments concurrently while preserving exact order.
    Repeated lines (e.g. song choruses, recurring phrases) are translated once
    per job, and instrumental/empty markers skip network calls entirely.
    """
    if not segments:
        return []

    unique_texts = []
    seen = set()
    for seg in segments:
        text = seg.get("text", "")
        if _is_marker_or_empty(text):
            continue
        key = text.strip()
        if key not in seen:
            seen.add(key)
            unique_texts.append(key)

    translations = {}
    if unique_texts:
        def _translate_one(item):
            idx, txt = item
            result = translate_with_retry(txt, target_lang, source_lang=source_lang)
            print(f"Translated unique segment {idx + 1}/{len(unique_texts)}")
            return txt, result

        # Execute concurrently without blocking when only 1 unique segment exists
        if len(unique_texts) == 1:
            key, val = _translate_one((0, unique_texts[0]))
            translations[key] = val
        else:
            for key, val in _TRANSLATION_EXECUTOR.map(_translate_one, enumerate(unique_texts)):
                translations[key] = val

    out = []
    for seg in segments:
        text = seg.get("text", "")
        if _is_marker_or_empty(text):
            out.append({**seg, "translated_text": text})
        else:
            out.append({**seg, "translated_text": translations[text.strip()]})
    return out


def optimize_for_speech(text):
    """
    Simplify complex punctuation and strip problematic characters for TTS.
    """
    if not text:
        return ""

    text = text.replace(" (", ", ").replace(")", "")
    text = _URL_RE.sub("", text)
    text = _HASH_AT_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()
