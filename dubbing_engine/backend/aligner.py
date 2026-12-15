"""
High-accuracy duration & inter-word gap alignment engine.

Uses Whisper refined word timestamps (source) and Edge TTS WordBoundary events
(target) together with fast FFmpeg WSOLA time-stretching to match:
  1. Exact segment start/end times and total audio duration.
  2. Inter-word and clause pauses inside each segment (1:1 when word counts
     match, or monotonic anchor-aligned with punctuation preference otherwise).
"""

import unicodedata
import numpy as np

from . import audio_utils
from .config import (
    HARD_MAX_TEMPO_SPEEDUP,
    INTRA_WORD_GAP_MIN,
    MAX_TEMPO_SLOWDOWN,
    MAX_TEMPO_SPEEDUP,
    TIMING_FADE_MS,
)

# Typical base-character (syllable-like) speaking rates at Edge TTS rate="+0%"
_BASE_CHARS_PER_SEC = {
    "en": 13.5,
    "ta": 10.5,
    "te": 10.5,
    "hi": 11.5,
    "ml": 10.0,
    "kn": 10.5,
}

_PUNCTUATION_BREAK_CHARS = {",", ";", ":", ".", "!", "?", "।", "—", "–", "-"}


def _count_spoken_units(text: str) -> int:
    """
    Count base spoken character units (ignores combining marks so Indic abugida
    scripts aren't systematically overestimated relative to Latin scripts).
    """
    count = 0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N"):
            count += 1
    return count


def estimate_tts_rate_percent(
    text: str,
    target_active_duration: float,
    lang: str = "ta",
    emotion_offset: int = 0,
    min_pct: int = -25,
    max_pct: int = 35,
) -> str:
    """
    Predict a damped Edge TTS rate adjustment so the very first synthesis pass
    lands close to target_active_duration (avoiding extra network round-trips
    and keeping local FFmpeg atempo adjustments small and natural).
    """
    units = _count_spoken_units(text or "")
    if units == 0 or target_active_duration <= 0.15:
        pct = max(min_pct, min(max_pct, int(emotion_offset)))
        return f"{pct:+d}%"

    expected_cps = _BASE_CHARS_PER_SEC.get(lang, 11.5)
    estimated_dur = units / expected_cps
    raw_ratio = estimated_dur / target_active_duration
    # Damped estimate: let local atempo perform the exact residual fit cleanly.
    raw_delta_pct = (raw_ratio - 1.0) * 100.0 * 0.70
    combined = int(round(raw_delta_pct + emotion_offset))
    pct = max(min_pct, min(max_pct, combined))
    return f"{pct:+d}%"


def extract_word_gaps(
    words: list,
    seg_start: float,
    seg_end: float,
    min_gap: float = INTRA_WORD_GAP_MIN,
) -> dict:
    """
    Extract inter-word pause metadata from refined source word timestamps.
    """
    seg_dur = max(0.0, float(seg_end) - float(seg_start))
    if not words or len(words) < 2 or seg_dur <= 0:
        return {
            "gaps": [],
            "total_gap_duration": 0.0,
            "active_speech_duration": seg_dur,
        }

    gaps = []
    total_gap = 0.0
    for i in range(len(words) - 1):
        g_start = float(words[i]["end"])
        g_end = float(words[i + 1]["start"])
        g_dur = g_end - g_start
        if g_dur >= min_gap:
            center = 0.5 * (g_start + g_end)
            rel_pos = max(0.0, min(1.0, (center - seg_start) / seg_dur))
            has_punct = any(ch in _PUNCTUATION_BREAK_CHARS for ch in str(words[i].get("word", ""))[-2:])
            gaps.append(
                {
                    "after_index": i,
                    "start": g_start,
                    "end": g_end,
                    "duration": g_dur,
                    "rel_pos": rel_pos,
                    "has_punct": has_punct,
                }
            )
            total_gap += g_dur

    # Cap gap total defensively so active speech never collapses to zero
    total_gap = min(total_gap, seg_dur * 0.80)
    return {
        "gaps": gaps,
        "total_gap_duration": total_gap,
        "active_speech_duration": max(0.05, seg_dur - total_gap),
    }


def _force_sample_length(
    audio: np.ndarray,
    target_samples: int,
    sr: int,
    fade_ms: float = TIMING_FADE_MS,
) -> np.ndarray:
    """Pad with trailing silence or softly fade-trim to exact sample length."""
    arr = np.asarray(audio, dtype=np.float32)
    target_samples = max(0, int(target_samples))
    if target_samples == 0:
        return np.zeros(0, dtype=np.float32)
    if len(arr) == target_samples:
        return arr
    if len(arr) < target_samples:
        out = np.zeros(target_samples, dtype=np.float32)
        if len(arr) > 0:
            out[: len(arr)] = arr
        return out
    trimmed = arr[:target_samples]
    return audio_utils.apply_edge_fades(trimmed, sr, fade_ms=fade_ms)


def fit_duration_exact(
    audio: np.ndarray,
    target_duration: float,
    sr: int,
    max_slow: float = MAX_TEMPO_SLOWDOWN,
    max_fast: float = MAX_TEMPO_SPEEDUP,
    hard_max_fast: float = HARD_MAX_TEMPO_SPEEDUP,
    fade_ms: float = TIMING_FADE_MS,
    pad_align: str = "start",
) -> tuple[np.ndarray, float]:
    """
    Fit audio clip to target_duration cleanly using pitch-preserving FFmpeg atempo,
    keeping speech natural within [max_slow, max_fast] (or up to hard_max_fast if
    strictly necessary to fit without truncation), and ending at the exact sample count.
    Returns: (aligned_audio, applied_tempo_factor)
    """
    target_samples = max(1, int(round(target_duration * sr)))
    arr = np.asarray(audio, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros(target_samples, dtype=np.float32), 1.0

    current_dur = len(arr) / float(sr)
    raw_tempo = current_dur / max(target_duration, 1e-4)

    if raw_tempo > max_fast:
        # Allow speeding up toward hard_max_fast so words aren't truncated
        applied_tempo = min(raw_tempo, hard_max_fast)
    elif raw_tempo < max_slow:
        # Don't slow speech into robotic slow-motion; pad remainder with silence
        applied_tempo = max_slow
    else:
        applied_tempo = raw_tempo

    stretched = arr
    if abs(applied_tempo - 1.0) >= 0.02 and current_dur > 0.06:
        desired_dur = current_dur / applied_tempo
        stretched = audio_utils.time_stretch_ffmpeg(
            arr, desired_dur, sr=sr, max_slow=max_slow, max_fast=hard_max_fast
        )

    # Fine-fit final sample count cleanly
    if len(stretched) == target_samples:
        return stretched, applied_tempo
    if len(stretched) < target_samples:
        out = np.zeros(target_samples, dtype=np.float32)
        if pad_align == "center":
            offset = (target_samples - len(stretched)) // 2
        else:
            offset = 0
        out[offset : offset + len(stretched)] = stretched
        return out, applied_tempo

    # If still slightly longer than target_samples (e.g. > hard_max_fast or rounding)
    if len(stretched) - target_samples <= int(sr * 0.05):
        return _force_sample_length(stretched, target_samples, sr, fade_ms=fade_ms), applied_tempo

    # Try one tight corrective pass up to hard_max_fast before resorting to fade-trim
    stretched_dur = len(stretched) / float(sr)
    if stretched_dur > target_duration and applied_tempo < hard_max_fast - 0.01:
        extra_budget = hard_max_fast / applied_tempo
        stretched = audio_utils.time_stretch_ffmpeg(
            stretched, target_duration, sr=sr, max_slow=1.0, max_fast=max(1.0, extra_budget)
        )
        applied_tempo = current_dur / max(len(stretched) / float(sr), 1e-4)

    return _force_sample_length(stretched, target_samples, sr, fade_ms=fade_ms), applied_tempo


def _find_acoustic_valley(
    audio: np.ndarray,
    sr: int,
    left_s: float,
    right_s: float,
) -> tuple[int, float]:
    """
    Find the lowest-RMS sample index within [left_s, right_s] so splits never
    cut through a vowel/consonant. Returns (sample_index, valley_rms).
    """
    win = max(1, int(round(sr * 0.012)))
    lo = max(0, min(len(audio) - 1, int(round(left_s * sr))))
    hi = max(lo + 1, min(len(audio), int(round(right_s * sr))))
    seg = audio[lo:hi]
    if len(seg) <= win:
        rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
        return (lo + hi) // 2, rms

    rms_frames, hop = audio_utils.compute_frame_rms(seg, sr, hop_ms=4.0, win_ms=10.0)
    min_idx = int(np.argmin(rms_frames))
    sample_idx = lo + min_idx * hop + hop // 2
    sample_idx = max(lo, min(hi - 1, sample_idx))
    return sample_idx, float(rms_frames[min_idx])


def _map_source_gaps_to_target_breaks(
    src_gaps: list,
    src_word_count: int,
    tgt_words: list,
    trimmed_dur: float,
) -> list:
    """
    Map source inter-word gaps monotonically onto target word break indices.
    Returns sorted list of dicts:
      {"tgt_break_idx": k, "gap_duration": float, "src_gap_end": float, "src_gap_start": float}
    where tgt_break_idx k splits between tgt_words[k] and tgt_words[k+1].
    """
    n_tgt_breaks = len(tgt_words) - 1
    if not src_gaps or n_tgt_breaks <= 0 or trimmed_dur <= 0:
        return []

    # Case 1: Exact word count match -> direct 1:1 inter-word gap cloning!
    if src_word_count == len(tgt_words):
        return [
            {
                "tgt_break_idx": g["after_index"],
                "gap_duration": g["duration"],
                "src_gap_start": g["start"],
                "src_gap_end": g["end"],
            }
            for g in src_gaps
            if 0 <= g["after_index"] < n_tgt_breaks
        ]

    # Case 2: Different word counts -> monotonic DP/greedy anchor matching
    # preferring relative time position + punctuation breaks.
    tgt_breaks = []
    for k in range(n_tgt_breaks):
        mid = 0.5 * (tgt_words[k]["end"] + tgt_words[k + 1]["start"])
        rel_pos = max(0.0, min(1.0, mid / trimmed_dur))
        has_punct = any(ch in _PUNCTUATION_BREAK_CHARS for ch in str(tgt_words[k].get("text", ""))[-2:])
        tgt_breaks.append({"idx": k, "rel_pos": rel_pos, "has_punct": has_punct})

    merged = {}  # tgt_break_idx -> entry
    min_k = 0
    for g in src_gaps:
        best_k = None
        best_cost = float("inf")
        for tb in tgt_breaks[min_k:]:
            cost = abs(tb["rel_pos"] - g["rel_pos"])
            if tb["has_punct"]:
                cost -= 0.08 if g.get("has_punct") else 0.04
            if cost < best_cost:
                best_cost = cost
                best_k = tb["idx"]
        if best_k is None:
            continue
        if best_k in merged:
            merged[best_k]["gap_duration"] += g["duration"]
            merged[best_k]["src_gap_end"] = g["end"]
        else:
            merged[best_k] = {
                "tgt_break_idx": best_k,
                "gap_duration": g["duration"],
                "src_gap_start": g["start"],
                "src_gap_end": g["end"],
            }
        min_k = best_k

    return [merged[k] for k in sorted(merged.keys())]


def align_segment_audio(
    tts_audio: np.ndarray,
    target_duration: float,
    sr: int,
    word_boundaries: list = None,
    source_words: list = None,
    seg_start: float = 0.0,
    seg_end: float = None,
    max_slow: float = MAX_TEMPO_SLOWDOWN,
    max_fast: float = MAX_TEMPO_SPEEDUP,
    hard_max_fast: float = HARD_MAX_TEMPO_SPEEDUP,
    min_gap: float = INTRA_WORD_GAP_MIN,
    fade_ms: float = TIMING_FADE_MS,
) -> tuple[np.ndarray, dict]:
    """
    Align synthesized TTS audio to exact target_duration AND replicate source
    inter-word / clause pauses safely using acoustic valley detection.
    """
    target_duration = max(0.05, float(target_duration))
    target_samples = max(1, int(round(target_duration * sr)))
    raw_duration = len(tts_audio) / float(sr) if len(tts_audio) else 0.0

    if len(tts_audio) == 0:
        return np.zeros(target_samples, dtype=np.float32), {
            "raw_tts_duration": 0.0,
            "target_duration": target_duration,
            "aligned_duration": target_samples / float(sr),
            "gaps_matched": 0,
            "tempo_factor": 1.0,
        }

    # 1. Strip Edge TTS leading/trailing dead silence
    trimmed, trim_start_sample, _ = audio_utils.trim_silence(
        tts_audio, sr, top_db=34.0, pad_ms=15.0
    )
    trim_offset_s = trim_start_sample / float(sr)
    trimmed_dur = len(trimmed) / float(sr)

    # Shift target word boundaries to trimmed coordinate frame
    shifted_wb = []
    if word_boundaries:
        for wb in word_boundaries:
            s = max(0.0, min(trimmed_dur, float(wb["start"]) - trim_offset_s))
            e = max(s, min(trimmed_dur, float(wb["end"]) - trim_offset_s))
            shifted_wb.append({"text": wb.get("text", ""), "start": s, "end": e})

    if seg_end is None:
        seg_end = seg_start + target_duration

    src_gap_info = extract_word_gaps(source_words or [], seg_start, seg_end, min_gap=min_gap)
    src_gaps = src_gap_info["gaps"]

    # Fast path: no meaningful internal source gaps or no target word boundaries
    if not src_gaps or len(shifted_wb) < 2 or trimmed_dur < 0.12:
        aligned, tempo = fit_duration_exact(
            trimmed,
            target_duration,
            sr=sr,
            max_slow=max_slow,
            max_fast=max_fast,
            hard_max_fast=hard_max_fast,
            fade_ms=fade_ms,
        )
        return aligned, {
            "raw_tts_duration": round(raw_duration, 4),
            "target_duration": round(target_duration, 4),
            "aligned_duration": round(len(aligned) / float(sr), 4),
            "gaps_matched": 0,
            "tempo_factor": round(float(tempo), 3),
        }

    # 2. Map source gaps onto target word breaks
    mapped_breaks = _map_source_gaps_to_target_breaks(
        src_gaps,
        len(source_words or []),
        shifted_wb,
        trimmed_dur,
    )

    # 3. Validate acoustic split valleys (never slice inside loud vowels)
    clip_rms = float(np.sqrt(np.mean(trimmed * trimmed))) + 1e-6
    valley_thresh = max(0.025, clip_rms * 0.55)
    valid_splits = []
    prev_sample = 0
    min_chunk_samples = max(1, int(round(sr * 0.04)))

    for mb in mapped_breaks:
        k = mb["tgt_break_idx"]
        w_left = shifted_wb[k]
        w_right = shifted_wb[k + 1]
        left_s = max(w_left["start"] + 0.015, w_left["end"] - 0.045)
        right_s = min(w_right["end"] - 0.015, w_right["start"] + 0.045)
        if right_s <= left_s:
            mid = 0.5 * (w_left["end"] + w_right["start"])
            left_s = max(0.0, mid - 0.025)
            right_s = min(trimmed_dur, mid + 0.025)
        split_idx, valley_rms = _find_acoustic_valley(trimmed, sr, left_s, right_s)
        if (
            valley_rms <= valley_thresh
            and split_idx - prev_sample >= min_chunk_samples
            and len(trimmed) - split_idx >= min_chunk_samples
        ):
            valid_splits.append({**mb, "split_sample": split_idx})
            prev_sample = split_idx

    if not valid_splits:
        aligned, tempo = fit_duration_exact(
            trimmed,
            target_duration,
            sr=sr,
            max_slow=max_slow,
            max_fast=max_fast,
            hard_max_fast=hard_max_fast,
            fade_ms=fade_ms,
        )
        return aligned, {
            "raw_tts_duration": round(raw_duration, 4),
            "target_duration": round(target_duration, 4),
            "aligned_duration": round(len(aligned) / float(sr), 4),
            "gaps_matched": 0,
            "tempo_factor": round(float(tempo), 3),
        }

    # 4. Slice TTS chunks and compute exact source span durations
    chunks = []
    chunk_targets = []
    gap_targets = []
    prev_idx = 0
    prev_src_t = seg_start

    for sp in valid_splits:
        c = audio_utils.apply_edge_fades(trimmed[prev_idx : sp["split_sample"]], sr, fade_ms=fade_ms)
        chunks.append(c)
        chunk_targets.append(max(0.03, sp["src_gap_start"] - prev_src_t))
        gap_targets.append(max(0.0, sp["gap_duration"]))
        prev_idx = sp["split_sample"]
        prev_src_t = sp["src_gap_end"]

    last_c = audio_utils.apply_edge_fades(trimmed[prev_idx:], sr, fade_ms=fade_ms)
    chunks.append(last_c)
    chunk_targets.append(max(0.03, seg_end - prev_src_t))

    # Normalize chunk+gap targets to match target_duration exactly
    raw_plan_sum = sum(chunk_targets) + sum(gap_targets)
    if raw_plan_sum > 0 and abs(raw_plan_sum - target_duration) > 1e-4:
        scale = target_duration / raw_plan_sum
        chunk_targets = [d * scale for d in chunk_targets]
        gap_targets = [g * scale for g in gap_targets]

    # 5. Rebalance chunk durations gently if any chunk would require extreme stretching
    chunk_durs = [len(c) / float(sr) for c in chunks]
    min_allowed_targets = [d / hard_max_fast for d in chunk_durs]
    max_allowed_targets = [d / max_slow for d in chunk_durs]

    adj_chunk_targets = list(chunk_targets)
    adj_gap_targets = list(gap_targets)
    for j in range(len(chunks)):
        if adj_chunk_targets[j] < min_allowed_targets[j]:
            deficit = min_allowed_targets[j] - adj_chunk_targets[j]
            adj_chunk_targets[j] = min_allowed_targets[j]
            # Borrow from adjacent gap(s) first, preserving total segment duration
            for g_idx in (j, j - 1):
                if 0 <= g_idx < len(adj_gap_targets) and deficit > 0:
                    take = min(deficit, max(0.0, adj_gap_targets[g_idx] - 0.02))
                    adj_gap_targets[g_idx] -= take
                    deficit -= take
        elif adj_chunk_targets[j] > max_allowed_targets[j]:
            surplus = adj_chunk_targets[j] - max_allowed_targets[j]
            adj_chunk_targets[j] = max_allowed_targets[j]
            g_idx = min(j, len(adj_gap_targets) - 1)
            if g_idx >= 0:
                adj_gap_targets[g_idx] += surplus

    # Rescale speech chunks if total still exceeds target_duration
    plan_total = sum(adj_chunk_targets) + sum(adj_gap_targets)
    if plan_total > target_duration and sum(adj_chunk_targets) > 0:
        excess = plan_total - target_duration
        # First shrink gaps only if needed beyond zero surplus
        total_gaps = sum(adj_gap_targets)
        shrink_gaps = min(excess, total_gaps * 0.5)
        if total_gaps > 0 and shrink_gaps > 0:
            g_scale = (total_gaps - shrink_gaps) / total_gaps
            adj_gap_targets = [g * g_scale for g in adj_gap_targets]
            excess -= shrink_gaps
        if excess > 0:
            c_total = sum(adj_chunk_targets)
            c_scale = max(0.2, (c_total - excess) / c_total)
            adj_chunk_targets = [d * c_scale for d in adj_chunk_targets]

    # 6. Time-fit every chunk & assemble with exact silence gaps
    pieces = []
    tempos = []
    for j, c in enumerate(chunks):
        fitted, tempo = fit_duration_exact(
            c,
            adj_chunk_targets[j],
            sr=sr,
            max_slow=max_slow,
            max_fast=max_fast,
            hard_max_fast=hard_max_fast,
            fade_ms=fade_ms,
            pad_align="start",
        )
        pieces.append(fitted)
        tempos.append(tempo)
        if j < len(adj_gap_targets):
            g_samples = max(0, int(round(adj_gap_targets[j] * sr)))
            if g_samples > 0:
                pieces.append(np.zeros(g_samples, dtype=np.float32))

    assembled = np.concatenate(pieces) if pieces else np.zeros(target_samples, dtype=np.float32)
    assembled = _force_sample_length(assembled, target_samples, sr, fade_ms=fade_ms)

    return assembled, {
        "raw_tts_duration": round(raw_duration, 4),
        "target_duration": round(target_duration, 4),
        "aligned_duration": round(len(assembled) / float(sr), 4),
        "gaps_matched": len(valid_splits),
        "tempo_factor": round(float(np.mean(tempos)) if tempos else 1.0, 3),
    }
