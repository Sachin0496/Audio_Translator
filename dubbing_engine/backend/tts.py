import asyncio
import os
import edge_tts

from .config import DEFAULT_VOICE_MAP, LANGUAGE_VOICE_MAPS, VOICE_MAP


def _select_voice(voice_profile: str, lang: str) -> str:
    voice_map = LANGUAGE_VOICE_MAPS.get(lang, VOICE_MAP)
    voice = voice_map.get(voice_profile)
    if not voice:
        parts = voice_profile.split("_")
        if len(parts) >= 2:
            voice = voice_map.get(f"{parts[0]}_{parts[1]}_neutral")
    if not voice:
        voice = DEFAULT_VOICE_MAP.get("male_adult_neutral", "en-US-AndrewNeural")
    return voice


def emotion_rate_pitch_offsets(voice_profile: str) -> tuple[int, str]:
    """Return (rate_percent_offset, pitch_str) based on detected emotion."""
    if "happy" in voice_profile:
        return 8, "+0Hz"
    if "angry" in voice_profile:
        return 12, "+5Hz"
    if "sad" in voice_profile:
        return -10, "-5Hz"
    return 0, "+0Hz"


async def generate_speech_with_boundaries_async(
    text: str,
    voice_profile: str,
    output_path: str,
    lang: str = "ta",
    rate_override: str = None,
    connector=None,
) -> tuple[str, list]:
    """
    Generate speech using Edge TTS while capturing exact WordBoundary metadata
    in the same single streaming pass (zero extra API calls or latency).
    Returns: (output_path, [{"text", "start", "end"}, ...]) with times in seconds.
    """
    if not text or not text.strip():
        raise ValueError("Cannot generate speech for empty text")

    voice = _select_voice(voice_profile, lang)
    emotion_rate, pitch = emotion_rate_pitch_offsets(voice_profile)
    rate = rate_override if rate_override else f"{emotion_rate:+d}%"

    max_retries = 3
    for attempt in range(max_retries):
        boundary_mode = "WordBoundary" if attempt < max_retries - 1 else "SentenceBoundary"
        word_boundaries = []
        audio_written = 0
        try:
            communicate = edge_tts.Communicate(
                text,
                voice,
                rate=rate,
                pitch=pitch,
                boundary=boundary_mode,
                connector=connector,
            )
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "wb") as out_f:
                async for chunk in communicate.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        data = chunk.get("data", b"")
                        if data:
                            out_f.write(data)
                            audio_written += len(data)
                    elif ctype == "WordBoundary":
                        offset_s = float(chunk.get("offset", 0)) / 10_000_000.0
                        dur_s = float(chunk.get("duration", 0)) / 10_000_000.0
                        word_boundaries.append(
                            {
                                "text": chunk.get("text", ""),
                                "start": offset_s,
                                "end": offset_s + dur_s,
                            }
                        )

            if audio_written == 0 or not os.path.exists(output_path):
                raise RuntimeError("TTS output file was empty or not created")

            return output_path, word_boundaries
        except Exception as e:
            if os.path.exists(output_path) and audio_written == 0:
                try:
                    os.remove(output_path)
                except OSError:
                    pass
            if attempt < max_retries - 1:
                print(f"TTS attempt {attempt + 1} failed ({voice}): {e}, retrying...")
                await asyncio.sleep(2 ** attempt)
            else:
                raise


async def generate_speech_async(text, voice_profile, output_path, lang="ta"):
    """Backward-compatible wrapper returning output_path."""
    path, _ = await generate_speech_with_boundaries_async(
        text, voice_profile, output_path, lang=lang
    )
    return path


def generate_speech_sync(text, voice_profile, output_path, lang="ta"):
    """Synchronous wrapper for generate_speech_async."""
    asyncio.run(generate_speech_async(text, voice_profile, output_path, lang))
    return output_path
