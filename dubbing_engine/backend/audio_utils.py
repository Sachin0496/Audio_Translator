import os
import subprocess
import numpy as np
from .config import MAX_FILE_SIZE_BYTES, SAMPLE_RATE

# Supported audio formats
SUPPORTED_FORMATS = {'.mp3', '.wav', '.m4a', '.ogg', '.flac', '.aac', '.wma'}


def _build_atempo_filter(tempo: float) -> str:
    """Build a valid FFmpeg atempo filter chain for any positive tempo ratio."""
    tempo = float(tempo)
    if tempo <= 0:
        raise ValueError("tempo must be positive")
    filters = []
    while tempo < 0.5:
        filters.append("atempo=0.5")
        tempo /= 0.5
    while tempo > 2.0:
        filters.append("atempo=2.0")
        tempo /= 2.0
    filters.append(f"atempo={tempo:.6f}")
    return ",".join(filters)


def apply_edge_fades(audio: np.ndarray, sr: int, fade_ms: float = 6.0) -> np.ndarray:
    """Apply short raised-cosine fade-in/out to prevent clicks on splice boundaries."""
    if audio.size == 0 or fade_ms <= 0:
        return audio
    fade_samples = min(int(round(sr * fade_ms / 1000.0)), len(audio) // 2)
    if fade_samples <= 1:
        return audio
    out = audio.copy()
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32))
    if out.ndim == 1:
        out[:fade_samples] *= ramp
        out[-fade_samples:] *= ramp[::-1]
    else:
        out[:fade_samples, :] *= ramp[:, None]
        out[-fade_samples:, :] *= ramp[::-1, None]
    return out


def decode_audio_ffmpeg(file_path: str, sr: int = SAMPLE_RATE, mono: bool = True) -> np.ndarray:
    """
    Decode any FFmpeg-supported audio file straight into a float32 NumPy array.
    Avoids importing librosa/audioread and runs in a single fast subprocess pass.
    """
    channels = 1 if mono else 2
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", file_path,
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", str(channels),
        "-ar", str(sr),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg decode failed for {file_path}: {stderr}")

    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if not mono:
        usable = (len(audio) // 2) * 2
        audio = audio[:usable].reshape(-1, 2)
    return audio


def probe_audio_duration(file_path: str) -> float:
    """Probe audio duration quickly via ffprobe (falls back to soundfile)."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            dur = float(proc.stdout.strip())
            if dur > 0:
                return dur
    except Exception:
        pass

    import soundfile as sf

    return float(sf.info(file_path).duration)


def encode_audio_ffmpeg(audio: np.ndarray, output_path: str, sr: int, bitrate: str = "128k") -> str:
    """
    Encode a float32 NumPy array (mono 1D or stereo 2D) directly to MP3/WAV
    via a single FFmpeg pipe (or soundfile for WAV) with zero temp files.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot encode empty audio array")

    # Guard against clipping
    peak = float(np.max(np.abs(arr)))
    if peak > 0.99:
        arr = arr * (0.98 / peak)

    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".wav":
        import soundfile as sf

        sf.write(output_path, arr, sr, subtype="PCM_16")
        return output_path

    channels = 1 if arr.ndim == 1 else arr.shape[1]
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(sr),
        "-ac", str(channels),
        "-i", "-",
    ]
    if ext == ".mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", bitrate])
    cmd.append(output_path)

    proc = subprocess.run(cmd, input=np.ascontiguousarray(arr).tobytes(), capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg encode failed for {output_path}: {stderr}")
    return output_path


def time_stretch_ffmpeg(
    audio: np.ndarray,
    target_duration_seconds: float,
    sr: int = SAMPLE_RATE,
    max_slow: float = 0.5,
    max_fast: float = 2.0,
) -> np.ndarray:
    """
    Pitch-preserving WSOLA time-stretch via FFmpeg atempo piped through memory.
    Note: tempo = current_duration / target_duration (>1 speeds up, <1 slows down).
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or target_duration_seconds <= 0:
        return arr

    current_duration = len(arr) / sr
    if current_duration <= 0.02:
        return arr

    raw_tempo = current_duration / target_duration_seconds
    tempo = max(max_slow, min(max_fast, raw_tempo))

    # Skip subprocess if tempo is already within 2% of 1.0
    if abs(tempo - 1.0) < 0.02:
        return arr

    channels = 1 if arr.ndim == 1 else arr.shape[1]
    atempo_chain = _build_atempo_filter(tempo)
    cmd = [
        "ffmpeg", "-v", "error",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(sr),
        "-ac", str(channels),
        "-i", "-",
        "-filter:a", atempo_chain,
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(sr),
        "-ac", str(channels),
        "-",
    ]
    proc = subprocess.run(cmd, input=np.ascontiguousarray(arr).tobytes(), capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return arr

    stretched = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if channels > 1:
        usable = (len(stretched) // channels) * channels
        stretched = stretched[:usable].reshape(-1, channels)
    return stretched


def stretch_audio_to_duration(audio_path, target_duration_seconds, sr=SAMPLE_RATE):
    """
    Time-stretches audio to match target duration without changing pitch.
    Uses fast FFmpeg WSOLA (atempo) via pipe, with librosa fallback if unavailable.
    """
    audio = decode_audio_ffmpeg(audio_path, sr=sr, mono=True)
    current_duration = len(audio) / sr
    if current_duration <= 0 or target_duration_seconds <= 0:
        return audio

    tempo = max(0.5, min(2.0, current_duration / target_duration_seconds))
    if abs(tempo - 1.0) < 0.02:
        return audio

    try:
        return time_stretch_ffmpeg(audio, target_duration_seconds, sr=sr, max_slow=0.5, max_fast=2.0)
    except Exception as e:
        print(f"FFmpeg time-stretch failed: {e}, falling back to librosa")
        import librosa

        # librosa rate > 1 speeds up (shorter duration) -> rate = current / target
        return librosa.effects.time_stretch(audio, rate=tempo)


def compute_frame_rms(audio: np.ndarray, sr: int, hop_ms: float = 10.0, win_ms: float = 20.0):
    """Compute vectorized short-time RMS energy and hop size in samples."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    win = max(hop, int(round(sr * win_ms / 1000.0)))
    if len(arr) < win:
        rms_val = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0
        return np.array([rms_val], dtype=np.float32), hop

    n_frames = 1 + (len(arr) - win) // hop
    # Use prefix sum of squares for O(N) RMS computation with minimal RAM
    sq = np.empty(len(arr) + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(arr.astype(np.float64) ** 2, out=sq[1:])
    starts = np.arange(n_frames, dtype=np.int64) * hop
    rms = np.sqrt((sq[starts + win] - sq[starts]) / win).astype(np.float32)
    return rms, hop


def _adaptive_silence_threshold(rms: np.ndarray, top_db: float = 35.0) -> float:
    """Estimate an adaptive speech/silence RMS threshold robust to quiet/noisy clips."""
    if rms.size == 0:
        return 0.01
    p95 = float(np.percentile(rms, 95))
    p10 = float(np.percentile(rms, 10))
    if p95 <= 1e-6:
        return 1e-6
    ratio_thresh = p95 * (10.0 ** (-top_db / 20.0))
    # Stay slightly above steady noise floor when present, without drowning quiet speech
    floor_thresh = p10 * 1.8 if p10 < p95 * 0.2 else 0.0
    return max(0.004, min(p95 * 0.12, max(ratio_thresh, floor_thresh)))


def trim_silence(
    audio: np.ndarray,
    sr: int,
    top_db: float = 34.0,
    pad_ms: float = 15.0,
):
    """
    Trim leading and trailing silence using vectorized RMS energy.
    Returns: (trimmed_audio, start_sample, end_sample)
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr, 0, 0

    rms, hop = compute_frame_rms(arr, sr, hop_ms=10.0, win_ms=20.0)
    thresh = _adaptive_silence_threshold(rms, top_db=top_db)
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return arr, 0, len(arr)

    pad_samples = int(round(sr * pad_ms / 1000.0))
    win = max(hop, int(round(sr * 0.020)))
    start_sample = max(0, int(active[0]) * hop - pad_samples)
    end_sample = min(len(arr), int(active[-1]) * hop + win + pad_samples)
    if end_sample <= start_sample:
        return arr, 0, len(arr)
    return arr[start_sample:end_sample], start_sample, end_sample


def refine_word_timestamps(
    audio: np.ndarray,
    words: list,
    sr: int = SAMPLE_RATE,
    min_silence_s: float = 0.08,
    lead_pad_s: float = 0.02,
    tail_pad_s: float = 0.025,
) -> list:
    """
    Refine Whisper DTW word timestamps against actual acoustic RMS energy.
    Prevents Whisper from stretching words across leading/trailing or internal silence.
    """
    if not words or len(audio) == 0:
        return words

    rms, hop = compute_frame_rms(audio, sr, hop_ms=10.0, win_ms=20.0)
    hop_s = hop / float(sr)
    n_frames = len(rms)
    thresh = _adaptive_silence_threshold(rms, top_db=28.0)
    is_silent = rms < thresh
    total_dur = len(audio) / float(sr)

    def _to_frame(t: float) -> int:
        return max(0, min(n_frames - 1, int(round(t / hop_s))))

    min_sil_frames = max(2, int(round(min_silence_s / hop_s)))

    refined = [dict(w) for w in words]

    # 1. Trim leading silence absorbed into the very first word
    w0 = refined[0]
    f_start = _to_frame(w0["start"])
    f_end = _to_frame(w0["end"])
    if f_end > f_start + 1:
        active = np.flatnonzero(~is_silent[f_start : f_end + 1])
        if active.size > 0 and active[0] >= min_sil_frames:
            new_start = max(w0["start"], (f_start + int(active[0])) * hop_s - lead_pad_s)
            w0["start"] = min(new_start, max(w0["start"], w0["end"] - 0.03))

    # 2. Trim trailing silence absorbed into the very last word
    wl = refined[-1]
    f_start = _to_frame(wl["start"])
    f_end = _to_frame(wl["end"])
    if f_end > f_start + 1:
        active = np.flatnonzero(~is_silent[f_start : f_end + 1])
        if active.size > 0 and (f_end - f_start - int(active[-1])) >= min_sil_frames:
            new_end = min(wl["end"], (f_start + int(active[-1]) + 1) * hop_s + tail_pad_s)
            wl["end"] = max(new_end, min(wl["end"], wl["start"] + 0.03))

    # 3. Refine inter-word seams without ever collapsing an existing Whisper gap
    #    (e.g. a multi-second intro jingle/music break between utterances).
    for i in range(len(refined) - 1):
        curr_w = refined[i]
        next_w = refined[i + 1]
        orig_gap = next_w["start"] - curr_w["end"]

        if orig_gap >= min_silence_s:
            # Already a real gap: only trim silence strictly inside each edge word
            # (strictly preserving or widening the gap, never shrinking it).
            c_lo = _to_frame(curr_w["start"])
            c_hi = _to_frame(curr_w["end"])
            if c_hi > c_lo + 1:
                c_active = np.flatnonzero(~is_silent[c_lo : c_hi + 1])
                if c_active.size > 0 and (c_hi - c_lo - int(c_active[-1])) >= min_sil_frames:
                    new_end = min(curr_w["end"], (c_lo + int(c_active[-1]) + 1) * hop_s + tail_pad_s)
                    curr_w["end"] = max(curr_w["start"] + 0.03, new_end)

            n_lo = _to_frame(next_w["start"])
            n_hi = _to_frame(next_w["end"])
            if n_hi > n_lo + 1:
                n_active = np.flatnonzero(~is_silent[n_lo : n_hi + 1])
                if n_active.size > 0 and int(n_active[0]) >= min_sil_frames:
                    new_start = max(next_w["start"], (n_lo + int(n_active[0])) * hop_s - lead_pad_s)
                    next_w["start"] = min(next_w["end"] - 0.03, new_start)
            continue

        search_lo = _to_frame(max(curr_w["start"] + 0.03, curr_w["end"] - 0.45))
        search_hi = _to_frame(min(next_w["end"] - 0.03, next_w["start"] + 0.45))
        if search_hi - search_lo < min_sil_frames:
            continue

        window_sil = is_silent[search_lo : search_hi + 1]
        best_len = 0
        best_run = None
        run_start = None
        for idx, val in enumerate(window_sil):
            if val and run_start is None:
                run_start = idx
            elif not val and run_start is not None:
                run_len = idx - run_start
                if run_len > best_len:
                    best_len = run_len
                    best_run = (search_lo + run_start, search_lo + idx)
                run_start = None
        if run_start is not None:
            run_len = len(window_sil) - run_start
            if run_len > best_len:
                best_len = run_len
                best_run = (search_lo + run_start, search_lo + len(window_sil))

        if best_run is not None and best_len >= min_sil_frames:
            sil_start_s = best_run[0] * hop_s
            sil_end_s = best_run[1] * hop_s
            snapped_end = max(curr_w["start"] + 0.02, min(sil_start_s + tail_pad_s, sil_end_s))
            snapped_start = min(next_w["end"] - 0.02, max(sil_end_s - lead_pad_s, snapped_end))
            # Only apply if it creates/widens silence without shrinking an existing gap
            if snapped_end <= snapped_start and (snapped_start - snapped_end) > orig_gap:
                curr_w["end"] = snapped_end
                next_w["start"] = snapped_start

    # 4. Clamp bounds & guarantee monotonicity
    prev_end = 0.0
    for w in refined:
        w["start"] = max(prev_end, min(total_dur, float(w["start"])))
        w["end"] = max(w["start"] + 0.02, min(total_dur, float(w["end"])))
        prev_end = w["end"]

    return refined


def _detect_audio_type(audio: np.ndarray, duration: float, sr: int = SAMPLE_RATE) -> str:
    """Fast heuristic to distinguish songs from speech without heavy spectral transforms."""
    if duration <= 15.0 or len(audio) == 0:
        return "speech"
    rms_frames, _ = compute_frame_rms(audio, sr, hop_ms=20.0, win_ms=40.0)
    energy = float(np.mean(rms_frames)) if rms_frames.size else 0.0
    p90 = float(np.percentile(rms_frames, 90)) if rms_frames.size else 0.0
    active_ratio = float(np.mean(rms_frames > max(0.015, p90 * 0.12))) if rms_frames.size else 0.0
    # Songs sustain continuous energy (backing track) across most frames
    if energy > 0.25 and active_ratio > 0.72:
        return "song"
    return "speech"


def inspect_audio_file(file_path, file_size, mode="auto"):
    """
    Validate and decode an audio file ONCE.
    Returns: (is_valid, error_message, audio_type, audio_array, duration_seconds)
    """
    if file_size > MAX_FILE_SIZE_BYTES:
        return (
            False,
            f"File size ({file_size / 1024 / 1024:.1f}MB) exceeds maximum ({MAX_FILE_SIZE_BYTES / 1024 / 1024:.0f}MB)",
            None,
            None,
            0.0,
        )

    file_ext = os.path.splitext(file_path)[1].lower()
    if file_ext not in SUPPORTED_FORMATS:
        return (
            False,
            f"Unsupported format: {file_ext}. Supported: {', '.join(sorted(SUPPORTED_FORMATS))}",
            None,
            None,
            0.0,
        )

    if not os.path.exists(file_path):
        return False, "File not found", None, None, 0.0

    if not os.access(file_path, os.R_OK):
        return False, "File is not readable", None, None, 0.0

    try:
        audio = decode_audio_ffmpeg(file_path, sr=SAMPLE_RATE, mono=True)
        duration = len(audio) / float(SAMPLE_RATE)
        if duration < 0.5:
            return False, "Audio file is too short (minimum 0.5 seconds)", None, None, duration

        if mode in ("speech", "song"):
            audio_type = mode
        else:
            audio_type = _detect_audio_type(audio, duration, sr=SAMPLE_RATE)

        return True, None, audio_type, audio, duration
    except Exception as e:
        return False, f"Invalid audio file: {str(e)}", None, None, 0.0


def validate_audio_file(file_path, file_size):
    """
    Validates audio file before processing (backward-compatible wrapper).
    Returns: (is_valid, error_message, is_speech_or_song)
    """
    is_valid, error_msg, audio_type, _, _ = inspect_audio_file(file_path, file_size)
    return is_valid, error_msg, audio_type


def load_audio(file_path, sr=SAMPLE_RATE):
    """Load audio file to mono float32 numpy array using fast FFmpeg decoding."""
    try:
        return decode_audio_ffmpeg(file_path, sr=sr, mono=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load audio: {str(e)}")


def save_audio(audio, file_path, sr=SAMPLE_RATE):
    """Save numpy array to audio file with error handling."""
    try:
        import soundfile as sf

        sf.write(file_path, audio, sr)
        return file_path
    except Exception as e:
        raise RuntimeError(f"Failed to save audio: {str(e)}")


def reduce_noise(audio, sr=SAMPLE_RATE):
    """Apply noise reduction to audio with error handling (lazy import)."""
    try:
        import noisereduce as nr

        return nr.reduce_noise(y=audio, sr=sr, prop_decrease=0.8)
    except Exception as e:
        print(f"Noise reduction failed: {e}")
        return audio


def normalize_audio(file_path):
    """Normalize audio levels using pydub with error handling (lazy import)."""
    try:
        from pydub import AudioSegment

        audio = AudioSegment.from_file(file_path)
        normalized = audio.normalize()
        file_ext = os.path.splitext(file_path)[1][1:] or "mp3"
        normalized.export(file_path, format=file_ext)
        return file_path
    except Exception as e:
        print(f"Audio normalization failed: {e}")
        return file_path


def split_segment(audio, start_ms, end_ms, sr=SAMPLE_RATE):
    """Extract a segment from the audio array."""
    start_sample = max(0, int((start_ms / 1000.0) * sr))
    end_sample = min(len(audio), int((end_ms / 1000.0) * sr))
    return audio[start_sample:end_sample]


def get_audio_duration(file_path):
    """Return duration of audio in seconds with error handling."""
    try:
        return probe_audio_duration(file_path)
    except Exception as e:
        raise RuntimeError(f"Failed to get audio duration: {str(e)}")
