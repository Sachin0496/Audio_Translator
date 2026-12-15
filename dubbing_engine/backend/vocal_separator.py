"""
Vocal isolation using Demucs.
Optimized for low-end CPUs (no librosa overhead, direct WAV output, tunable
shifts/overlap/jobs, dynamic timeout, and stereo-preserving remixing).
"""

import os
import sys
import subprocess
import numpy as np
from typing import Tuple

from . import audio_utils
from .config import CPU_THREADS


def _choose_demucs_jobs(profile_cfg: dict = None) -> int:
    profile_name = (profile_cfg or {}).get("profile_name", "balanced")
    if profile_name == "fast" or CPU_THREADS <= 2:
        # Single worker keeps peak RAM low on constrained devices
        return 1
    return min(4, max(1, CPU_THREADS // 2))


def separate_vocals_demucs(
    audio_path: str,
    output_dir: str = None,
    profile_cfg: dict = None,
    duration_seconds: float = None,
) -> Tuple[str, str]:
    """
    Separate vocals from background music using Demucs.
    Writes uncompressed WAV directly (avoids wasted MP3 encode/re-decode).
    Returns: (vocals_path, music_path)
    """
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(audio_path), "separated")
    os.makedirs(output_dir, exist_ok=True)

    cfg = profile_cfg or {}
    shifts = int(cfg.get("demucs_shifts", 0))
    overlap = float(cfg.get("demucs_overlap", 0.15))
    jobs = _choose_demucs_jobs(cfg)

    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass

    if duration_seconds is None:
        try:
            duration_seconds = audio_utils.probe_audio_duration(audio_path)
        except Exception:
            duration_seconds = 180.0
    timeout_s = max(300, int(duration_seconds * 15))

    try:
        print(
            f"Separating vocals using Demucs (device={device}, shifts={shifts}, "
            f"overlap={overlap}, jobs={jobs}, timeout={timeout_s}s)..."
        )
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        cmd = [
            sys.executable, "-m", "demucs",
            "-n", "htdemucs",
            "-d", device,
            "--two-stems=vocals",
            "--shifts", str(shifts),
            "--overlap", f"{overlap:.2f}",
            "-o", output_dir,
        ]
        if device == "cpu" and jobs > 1:
            cmd.extend(["-j", str(jobs)])
        cmd.append(audio_path)

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if result.returncode != 0:
            raise RuntimeError(f"Demucs failed with code {result.returncode}: {result.stderr}")

        separator_dir = os.path.join(output_dir, "htdemucs", base_name)
        vocals_path = _find_stem_file(separator_dir, ("vocals.wav", "vocals.mp3"))
        music_path = _find_stem_file(
            separator_dir, ("no_vocals.wav", "other.wav", "no_vocals.mp3", "other.mp3")
        )

        if not vocals_path or not music_path:
            raise RuntimeError(
                f"Demucs output files not found in {separator_dir}."
            )

        print(f"Vocals extracted: {vocals_path}")
        print(f"Instrumental extracted: {music_path}")
        return vocals_path, music_path

    except FileNotFoundError:
        raise RuntimeError(
            "Demucs not found. Install with: pip install demucs"
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Vocal separation timed out after {timeout_s}s. Try Fast (Low-End Device) mode."
        )
    except Exception as e:
        raise RuntimeError(f"Vocal separation failed: {str(e)}")


def _find_stem_file(directory: str, candidates: Tuple[str, ...]):
    for name in candidates:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None


def load_and_process_vocals(vocals_path: str, sr: int = 16000) -> np.ndarray:
    """Load and RMS-normalize vocals for transcription/analysis."""
    audio = audio_utils.decode_audio_ffmpeg(vocals_path, sr=sr, mono=True)
    current_rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
    if current_rms > 1e-6:
        audio = audio * (0.2 / current_rms)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio * (0.99 / peak)
    return audio


def _match_length_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) == target_len:
        return arr
    if len(arr) < target_len:
        out = np.zeros(target_len, dtype=np.float32)
        if len(arr) > 0:
            out[: len(arr)] = arr
        return out
    return arr[:target_len]


def _match_length_2d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) == target_len:
        return arr
    if len(arr) < target_len:
        out = np.zeros((target_len, arr.shape[1]), dtype=np.float32)
        if len(arr) > 0:
            out[: len(arr), :] = arr
        return out
    return arr[:target_len, :]


def remix_audio(
    vocals_path: str,
    music_path: str,
    output_path: str,
    vocal_level: float = 0.75,
    music_level: float = 0.45,
    target_duration: float = None,
    bitrate: str = "128k",
) -> str:
    """
    Remix translated mono vocals with the original stereo instrumental without
    truncating to the shorter track, preserving full song duration.
    """
    print("Remixing translated vocals with original instrumental...")
    try:
        sr = 44100
        try:
            import soundfile as sf

            sr = int(sf.info(music_path).samplerate)
        except Exception:
            pass

        music = audio_utils.decode_audio_ffmpeg(music_path, sr=sr, mono=False)
        vocals = audio_utils.decode_audio_ffmpeg(vocals_path, sr=sr, mono=True)

        target_len = int(round(target_duration * sr)) if target_duration else len(music)
        if target_len <= 0:
            raise ValueError("Invalid target remix length")

        music = _match_length_2d(music, target_len)
        vocals = _match_length_1d(vocals, target_len)

        v_peak = float(np.max(np.abs(vocals)))
        m_peak = float(np.max(np.abs(music)))
        if v_peak > 1e-6:
            vocals = vocals * (vocal_level / v_peak)
        if m_peak > 1e-6:
            music = music * (music_level / m_peak)

        mixed = music + vocals[:, None]
        peak = float(np.max(np.abs(mixed)))
        if peak > 0.99:
            mixed = mixed * (0.98 / peak)

        audio_utils.encode_audio_ffmpeg(mixed, output_path, sr=sr, bitrate=bitrate)
        print(f"Remixed audio saved: {output_path}")
        return output_path
    except Exception as e:
        raise RuntimeError(f"Remixing failed: {str(e)}")


def check_demucs_installed() -> bool:
    """Check if Demucs is installed and working."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "demucs", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def install_demucs_instructions() -> str:
    """Get installation instructions for Demucs."""
    return (
        "To enable SONG translation, install Demucs:\n"
        "  pip install demucs\n"
        "Then restart the server."
    )
