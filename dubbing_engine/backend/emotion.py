"""
Fast pure-NumPy emotion & voice-characteristic estimator.
Avoids importing librosa / computing full STFT piptrack for low-end speed and
estimates true fundamental frequency (F0) within the human vocal range.
"""

import numpy as np
from .config import MIN_SEGMENT_DURATION


def _estimate_f0_autocorr(audio: np.ndarray, sr: int = 16000, fmin: float = 65.0, fmax: float = 400.0) -> float:
    """
    Estimate median fundamental pitch (Hz) over up to 3 evenly spaced voiced
    windows using normalized FFT autocorrelation (O(N log N), < 0.5ms/segment).
    """
    frame_len = min(len(audio), int(sr * 0.04))  # 40ms window
    if frame_len < 128:
        return 150.0

    min_lag = max(1, int(sr / fmax))
    max_lag = min(frame_len - 1, int(sr / fmin))
    if max_lag <= min_lag:
        return 150.0

    if len(audio) <= frame_len:
        starts = [0]
    else:
        max_start = len(audio) - frame_len
        starts = [int(max_start * frac) for frac in (0.2, 0.5, 0.8)]

    n_fft = 1 << int(np.ceil(np.log2(frame_len * 2)))
    window = np.hanning(frame_len).astype(np.float32)
    f0_estimates = []

    for s in starts:
        frame = audio[s : s + frame_len].astype(np.float32)
        frame = frame - np.mean(frame)
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.008:
            continue

        x = frame * window
        spec = np.fft.rfft(x, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
        if ac[0] <= 1e-8:
            continue
        ac = ac / ac[0]

        search = ac[min_lag : max_lag + 1]
        peak_rel = int(np.argmax(search))
        peak_val = float(search[peak_rel])
        if peak_val >= 0.30:
            lag = min_lag + peak_rel
            f0_estimates.append(sr / float(lag))

    if not f0_estimates:
        return 150.0
    pitch = float(np.median(f0_estimates))
    return pitch if np.isfinite(pitch) else 150.0


def detect_segment_emotion(audio_segment, sr=16000):
    """
    Extracts pitch (F0), RMS energy, gender, age group, and coarse emotion.
    Returns safe defaults for segments that are too short or silent.
    """
    arr = np.asarray(audio_segment, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)

    min_samples = int(MIN_SEGMENT_DURATION * sr)
    if len(arr) < min_samples:
        return {
            "gender": "male",
            "age": "adult",
            "emotion": "neutral",
            "pitch": 150.0,
            "energy": 0.02,
        }

    try:
        avg_energy = float(np.sqrt(np.mean(arr * arr)))
        if not np.isfinite(avg_energy):
            avg_energy = 0.02
        pitch = _estimate_f0_autocorr(arr, sr=sr)

        gender = "male"
        age = "adult"
        if pitch > 180.0:
            gender = "female"
            if pitch > 265.0:
                age = "child"
        elif pitch < 95.0:
            age = "elderly"

        emotion = "neutral"
        if avg_energy > 0.07:
            emotion = "happy" if pitch > 195.0 else "angry"
        elif avg_energy < 0.015:
            emotion = "sad"

        return {
            "gender": gender,
            "age": age,
            "emotion": emotion,
            "pitch": round(pitch, 1),
            "energy": round(avg_energy, 5),
        }
    except Exception as e:
        print(f"Emotion detection failed: {e}, returning defaults")
        return {
            "gender": "male",
            "age": "adult",
            "emotion": "neutral",
            "pitch": 150.0,
            "energy": 0.02,
        }


def get_character_voice_profile(features, lang="en"):
    """
    Maps detected features to a character voice profile string: {gender}_{age}_{emotion}.
    """
    from .config import LANGUAGE_VOICE_MAPS

    profile = f"{features['gender']}_{features['age']}_{features['emotion']}"
    voice_map = LANGUAGE_VOICE_MAPS.get(lang, {})

    if profile in voice_map:
        return profile
    fallback_profile = f"{features['gender']}_{features['age']}_neutral"
    if fallback_profile in voice_map:
        return fallback_profile
    return "male_adult_neutral"
