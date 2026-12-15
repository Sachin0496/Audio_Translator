import re
import threading
import numpy as np
import torch
import whisper

from . import audio_utils
from .config import (
    CPU_THREADS,
    MAX_SEGMENT_DURATION,
    SAMPLE_RATE,
    WORD_GAP_SPLIT_THRESHOLD,
)

_model = None
_model_name = None
_model_lock = threading.Lock()
_threads_configured = False

_SENTENCE_END_CHARS = (".", "?", "!", "।")


def _configure_torch_threads():
    global _threads_configured
    if not _threads_configured:
        try:
            if not torch.cuda.is_available():
                torch.set_num_threads(CPU_THREADS)
        except Exception:
            pass
        _threads_configured = True


def get_model(model_name="base"):
    """Load the whisper model lazily with CPU thread tuning."""
    global _model, _model_name
    _configure_torch_threads()
    with _model_lock:
        if _model is None or _model_name != model_name:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = whisper.load_model(model_name, device=device)
            _model_name = model_name
    return _model


def unload_model():
    """Release cached Whisper model memory (helpful on low-RAM devices)."""
    global _model, _model_name
    with _model_lock:
        _model = None
        _model_name = None


def _trim_dead_silence_bounds(audio: np.ndarray, sr: int = SAMPLE_RATE, pad_s: float = 0.35):
    """
    Find non-dead-silence bounds so Whisper doesn't waste 30s windows on empty
    leading/trailing silence, while keeping exact time offset for timestamps.
    """
    if audio.size == 0:
        return 0, 0
    rms, hop = audio_utils.compute_frame_rms(audio, sr, hop_ms=20.0, win_ms=40.0)
    # Conservative threshold: only skip truly dead silence (< ~ -54 dBFS)
    active = np.flatnonzero(rms >= 0.002)
    if active.size == 0:
        return 0, len(audio)
    pad = int(round(pad_s * sr))
    lo = max(0, int(active[0]) * hop - pad)
    hi = min(len(audio), int(active[-1]) * hop + int(0.04 * sr) + pad)
    # Only slice when at least 1.0s can actually be saved
    if lo < sr and (len(audio) - hi) < sr:
        return 0, len(audio)
    return lo, hi


def build_segments_from_words(
    words: list,
    target_segment_duration: float = MAX_SEGMENT_DURATION,
    gap_split_threshold: float = WORD_GAP_SPLIT_THRESHOLD,
) -> list:
    """
    Build pause-accurate utterance segments from refined word timestamps.
    - Splits whenever inter-word silence >= gap_split_threshold so large pauses
      remain exact on the output timeline.
    - Splits long continuous runs cleanly at sentence punctuation or largest gap.
    - Retains exact word timestamps on every segment for intra-segment alignment.
    """
    if not words:
        return []

    segments = []
    current = [words[0]]

    def _flush(buf):
        if not buf:
            return
        text = "".join(w["word"] for w in buf).strip()
        if not text:
            return
        segments.append(
            {
                "text": text,
                "start": float(buf[0]["start"]),
                "end": float(buf[-1]["end"]),
                "words": [
                    {
                        "word": str(w["word"]).strip(),
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                    }
                    for w in buf
                    if str(w["word"]).strip()
                ],
            }
        )

    hard_max = target_segment_duration * 1.6

    for w in words[1:]:
        prev = current[-1]
        gap = float(w["start"]) - float(prev["end"])
        cur_dur = float(prev["end"]) - float(current[0]["start"])
        prev_text = str(prev["word"]).strip()

        should_split = False
        if gap >= gap_split_threshold:
            should_split = True
        elif cur_dur >= target_segment_duration and (
            prev_text.endswith(_SENTENCE_END_CHARS)
            or (prev_text.endswith((",", ";", ":")) and gap >= 0.12)
            or gap >= 0.25
        ):
            should_split = True
        elif cur_dur >= hard_max:
            # Safety split inside a very long uninterrupted run at its widest gap
            best_idx = len(current)
            best_gap = -1.0
            half = max(1, len(current) // 2)
            for idx in range(half, len(current)):
                g = float(current[idx]["start"]) - float(current[idx - 1]["end"])
                if g > best_gap:
                    best_gap = g
                    best_idx = idx
            if 0 < best_idx < len(current):
                _flush(current[:best_idx])
                current = current[best_idx:]
            else:
                should_split = True

        if should_split:
            _flush(current)
            current = [w]
        else:
            current.append(w)

    _flush(current)
    return segments


def transcribe_full_audio(
    file_path,
    target_segment_duration=MAX_SEGMENT_DURATION,
    model_name="base",
    audio_array=None,
    total_duration=None,
    gap_split_threshold=WORD_GAP_SPLIT_THRESHOLD,
):
    """
    Transcribe audio with word-level timestamps refined against actual RMS energy.
    Accepts a pre-decoded 16kHz float32 numpy array to avoid duplicate decoding.
    """
    if audio_array is None:
        audio = audio_utils.decode_audio_ffmpeg(file_path, sr=SAMPLE_RATE, mono=True)
    else:
        audio = np.asarray(audio_array, dtype=np.float32)

    if total_duration is None:
        total_duration = len(audio) / float(SAMPLE_RATE)

    if audio.size == 0:
        return {
            "text": "",
            "segments": [],
            "language": "en",
            "total_duration": 0.0,
        }

    trim_lo, trim_hi = _trim_dead_silence_bounds(audio, sr=SAMPLE_RATE)
    offset_s = trim_lo / float(SAMPLE_RATE)
    whisper_audio = audio[trim_lo:trim_hi] if (trim_lo > 0 or trim_hi < len(audio)) else audio

    model = get_model(model_name)
    use_fp16 = torch.cuda.is_available()

    # Single-pass deterministic greedy decoding avoids up to 6x temperature-fallback
    # retries on low-end CPUs while word_timestamps=True captures exact word gaps.
    options = {
        "fp16": use_fp16,
        "language": None,
        "task": "transcribe",
        "best_of": 1,
        "beam_size": 1,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "no_speech_threshold": 0.6,
        "hallucination_silence_threshold": 0.5,
    }

    result = model.transcribe(whisper_audio, **options)

    # Flatten word-level timestamps and offset back to full timeline
    raw_words = []
    for s in result.get("segments", []):
        seg_words = s.get("words") or []
        if seg_words:
            for w in seg_words:
                txt = w.get("word", "")
                if not txt or not txt.strip():
                    continue
                ws = max(0.0, min(total_duration, float(w["start"]) + offset_s))
                we = max(ws + 0.02, min(total_duration, float(w["end"]) + offset_s))
                raw_words.append({"word": txt, "start": ws, "end": we})
        else:
            txt = s.get("text", "").strip()
            if txt and (float(s["end"]) - float(s["start"])) >= 0.15:
                ws = max(0.0, min(total_duration, float(s["start"]) + offset_s))
                we = max(ws + 0.05, min(total_duration, float(s["end"]) + offset_s))
                raw_words.append({"word": txt, "start": ws, "end": we})

    if raw_words:
        refined_words = audio_utils.refine_word_timestamps(
            audio, raw_words, sr=SAMPLE_RATE
        )
        segments = build_segments_from_words(
            refined_words,
            target_segment_duration=target_segment_duration,
            gap_split_threshold=gap_split_threshold,
        )
    else:
        segments = []

    print(
        f"Created {len(segments)} word-aligned segments "
        f"(model={model_name}, total duration={total_duration:.2f}s)"
    )

    return {
        "text": result.get("text", "").strip(),
        "segments": segments,
        "language": result.get("language", "en"),
        "total_duration": float(total_duration),
    }


def _split_long_segment(segment, target_duration=5.0):
    """
    Splits a long segment into smaller chunks at sentence boundaries.
    """
    text = segment["text"]
    start = segment["start"]
    end = segment["end"]
    total_duration = end - start

    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) <= 1:
        return [{"text": text, "start": start, "end": end}]

    sub_segments = []
    chars_per_second = len(text) / total_duration if total_duration > 0 else 1

    current_text = ""
    current_start = start

    for sentence in sentences:
        if current_text:
            current_text += " "
        current_text += sentence

        estimated_duration = len(current_text) / chars_per_second
        if estimated_duration > target_duration or sentence == sentences[-1]:
            current_end = min(end, start + estimated_duration)
            if current_text.strip():
                sub_segments.append(
                    {
                        "text": current_text.strip(),
                        "start": current_start,
                        "end": current_end,
                    }
                )
            current_text = ""
            current_start = current_end

    return sub_segments if sub_segments else [{"text": text, "start": start, "end": end}]


def merge_short_segments(segments, min_duration=0.5):
    """Merge segments that are too short to improve translation context."""
    merged = []
    if not segments:
        return merged

    current = dict(segments[0])
    for next_seg in segments[1:]:
        duration = current["end"] - current["start"]
        if duration < min_duration:
            current["text"] += " " + next_seg["text"]
            current["end"] = next_seg["end"]
            if "words" in current or "words" in next_seg:
                current["words"] = list(current.get("words", [])) + list(next_seg.get("words", []))
        else:
            merged.append(current)
            current = dict(next_seg)
    merged.append(current)
    return merged


def fill_gaps_in_segments(segments, total_duration):
    """
    Fill gaps in transcribed segments to ensure entire song is covered.
    Kept for backward compatibility with callers that want explicit gap markers.
    """
    if not segments:
        return [{"text": "[Instrumental]", "start": 0, "end": total_duration}]

    filled = []
    if segments[0]["start"] > 0.1:
        filled.append({"text": "[Instrumental Intro]", "start": 0, "end": segments[0]["start"]})

    for i, segment in enumerate(segments):
        filled.append(segment)
        if i < len(segments) - 1:
            gap_start = segment["end"]
            gap_end = segments[i + 1]["start"]
            if gap_end - gap_start > 0.5:
                filled.append(
                    {"text": "[Instrumental Break]", "start": gap_start, "end": gap_end}
                )

    last_segment_end = segments[-1]["end"]
    if total_duration - last_segment_end > 0.1:
        filled.append(
            {"text": "[Instrumental Outro]", "start": last_segment_end, "end": total_duration}
        )

    return filled
