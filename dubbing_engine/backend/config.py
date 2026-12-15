import os

# Base directory for the backend
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directories
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Ensure directories exist
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Audio Settings
SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000  # Matches Edge TTS native 24kHz output (zero resampling)
CHANNELS = 1

# CPU Threading
CPU_THREADS = max(1, os.cpu_count() or 1)

# Performance Profiles (tuned for low-end CPUs through high-accuracy setups)
PERFORMANCE_PROFILES = {
    "fast": {
        "whisper_model": "tiny",
        "demucs_shifts": 0,
        "demucs_overlap": 0.10,
        "output_sr": 16000,
        "mp3_bitrate": "96k",
        "edge_tts_rate_retry": False,
        "max_parallel_tts": 6,
    },
    "balanced": {
        "whisper_model": "base",
        "demucs_shifts": 0,
        "demucs_overlap": 0.15,
        "output_sr": OUTPUT_SAMPLE_RATE,
        "mp3_bitrate": "128k",
        "edge_tts_rate_retry": False,
        "max_parallel_tts": 6,
    },
    "accurate": {
        "whisper_model": "small",
        "demucs_shifts": 1,
        "demucs_overlap": 0.25,
        "output_sr": OUTPUT_SAMPLE_RATE,
        "mp3_bitrate": "192k",
        "edge_tts_rate_retry": True,
        "max_parallel_tts": 6,
    },
}

DEFAULT_PERFORMANCE_PROFILE = os.environ.get("DUB_SPEED_PROFILE", "auto").strip().lower()


def resolve_performance_profile(profile_name=None):
    """Resolve 'auto' or named performance profile into a concrete config dict."""
    requested = (profile_name or DEFAULT_PERFORMANCE_PROFILE or "auto").strip().lower()
    if requested == "auto":
        # Default to fast on 1-2 core CPU-only devices; balanced otherwise.
        has_cuda = False
        try:
            import torch

            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            pass
        if not has_cuda and CPU_THREADS <= 2:
            resolved = "fast"
        else:
            resolved = "balanced"
    elif requested in PERFORMANCE_PROFILES:
        resolved = requested
    else:
        resolved = "balanced"

    cfg = dict(PERFORMANCE_PROFILES[resolved])
    env_model = os.environ.get("WHISPER_MODEL", "").strip()
    if env_model:
        cfg["whisper_model"] = env_model
    cfg["profile_name"] = resolved
    return cfg


# Timing & Gap Alignment Settings
WORD_GAP_SPLIT_THRESHOLD = 0.45  # Split utterances on inter-word pauses >= 450ms
INTRA_WORD_GAP_MIN = 0.08        # Preserve intra-segment word gaps >= 80ms
MAX_TEMPO_SLOWDOWN = 0.72        # Natural lower bound for time-stretching (0.72x)
MAX_TEMPO_SPEEDUP = 1.65         # Natural upper bound before gap borrowing/clamping
HARD_MAX_TEMPO_SPEEDUP = 2.0     # Hard upper bound to avoid colliding with next segment
TIMING_FADE_MS = 6.0             # Raised-cosine fade on splice edges to avoid clicks
MAX_SEGMENT_DURATION = 6.0       # Target utterance duration when splitting long runs

# Audio Processing Limits
MAX_FILE_SIZE_MB = 500  # Maximum file size in MB
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
TRANSLATION_RETRY_COUNT = 3
TRANSLATION_RETRY_DELAY = 1  # seconds between retries
MAX_PARALLEL_TRANSLATION = 4
TTS_RETRY_COUNT = 2
MAX_PARALLEL_TTS = 6
MIN_SEGMENT_DURATION = 0.3  # seconds
SUPPORTED_LANGUAGES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada"
}

# Translation Method Configuration
# Options:
#   "seamless" - SeamlessM4T speech-to-speech (best quality, requires installation)
#   "enhanced" - TTS with prosody enhancement (good quality, no extra deps)
#   "standard" - Original TTS + time-stretching (fast but lower quality)
TRANSLATION_METHOD = "enhanced"  # Change to "seamless" if installed

# Prosody Enhancement Settings
USE_PROSODY_ENHANCEMENT = True  # Apply original audio characteristics to TTS
USE_PITCH_CONTOUR = True  # Apply original pitch characteristics
USE_ENERGY_ENVELOPE = True  # Apply original energy dynamics

# Seamless M4T Settings (if installed)
SEAMLESS_MODEL = "seamless_v2"  # or "seamless_v1"
SEAMLESS_USE_GPU = True  # Use GPU if available

# Language Code Mapping for SeamlessM4T
SEAMLESS_LANG_MAP = {
    "en": "eng",
    "ta": "tam",
    "hi": "hin",
    "te": "tel",
    "ml": "mal",
    "kn": "kan",
}

# Audio Processing Limits (defined above alongside performance profiles)

# Default Voice Mapping (Character-based)
# Format: {Gender}_{Age}_{Emotion}
VOICE_MAP = {
    # Male Adult
    "male_adult_neutral": "en-US-AndrewNeural",
    "male_adult_angry": "en-US-AndrewNeural",
    "male_adult_happy": "en-US-AndrewNeural",
    "male_adult_sad": "en-US-AndrewNeural",
    # Female Adult
    "female_adult_neutral": "en-US-AvaNeural",
    "female_adult_angry": "en-US-AvaNeural",
    "female_adult_happy": "en-US-AvaNeural",
    "female_adult_sad": "en-US-AvaNeural",
    # Child
    "child_neutral": "en-US-AnaNeural",
    "child_happy": "en-US-AnaNeural",
    "child_angry": "en-US-AnaNeural",
    "child_sad": "en-US-AnaNeural",
    # Elderly
    "elderly_male_neutral": "en-US-AndrewNeural",
    "elderly_female_neutral": "en-US-AvaNeural",
}

def _make_language_voice_map(male_voice, female_voice):
    voices = {}
    for gender, voice in (("male", male_voice), ("female", female_voice)):
        for age in ("adult", "young_adult", "child", "elderly"):
            for emotion in ("neutral", "angry", "happy", "sad"):
                voices[f"{gender}_{age}_{emotion}"] = voice

    for emotion in ("neutral", "angry", "happy", "sad"):
        voices[f"child_{emotion}"] = female_voice

    return voices


TAMIL_VOICE_MAP = _make_language_voice_map(
    "ta-IN-ValluvarNeural",
    "ta-IN-PallaviNeural",
)
HINDI_VOICE_MAP = _make_language_voice_map(
    "hi-IN-MadhurNeural",
    "hi-IN-SwaraNeural",
)
TELUGU_VOICE_MAP = _make_language_voice_map(
    "te-IN-MohanNeural",
    "te-IN-ShrutiNeural",
)
MALAYALAM_VOICE_MAP = _make_language_voice_map(
    "ml-IN-MidhunNeural",
    "ml-IN-SobhanaNeural",
)
KANNADA_VOICE_MAP = _make_language_voice_map(
    "kn-IN-GaganNeural",
    "kn-IN-SapnaNeural",
)

# Voice Map Fallbacks and Routing
DEFAULT_VOICE_MAP = {
    "male_adult_neutral": "en-US-AndrewNeural",
    "female_adult_neutral": "en-US-AvaNeural",
}

# Language-specific voice map routing
LANGUAGE_VOICE_MAPS = {
    "en": VOICE_MAP,
    "ta": TAMIL_VOICE_MAP,
    "hi": HINDI_VOICE_MAP,
    "te": TELUGU_VOICE_MAP,
    "ml": MALAYALAM_VOICE_MAP,
    "kn": KANNADA_VOICE_MAP,
}
