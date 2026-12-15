from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import asyncio
import os
import shutil
import sys
import time
import uuid

if os.name == "nt":
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")

from .manager import pipeline_manager
from .config import (
    LANGUAGE_VOICE_MAPS,
    OUTPUTS_DIR,
    PERFORMANCE_PROFILES,
    SUPPORTED_LANGUAGES,
    UPLOADS_DIR,
)
from . import audio_utils
from . import tts

app = FastAPI(title="Professional Audio Dubbing Engine")

# Store job data in memory for the session
job_sessions = {}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _serialize_segment_public(seg: dict) -> dict:
    """Return frontend-friendly segment payload without internal disk paths."""
    return {
        "start": seg.get("start", 0.0),
        "end": seg.get("end", 0.0),
        "duration": seg.get("duration", 0.0),
        "aligned_duration": seg.get("aligned_duration", seg.get("duration", 0.0)),
        "raw_tts_duration": seg.get("raw_tts_duration", seg.get("duration", 0.0)),
        "gaps_matched": seg.get("gaps_matched", 0),
        "tempo_factor": seg.get("tempo_factor", 1.0),
        "emotion": seg.get("emotion", "neutral"),
        "gender": seg.get("gender", "male"),
        "age_group": seg.get("age_group", "adult"),
        "voice_profile": seg.get("voice_profile", "male_adult_neutral"),
        "original_text": seg.get("original_text", ""),
        "translated_text": seg.get("translated_text", ""),
    }


@app.on_event("startup")
async def startup_event():
    # Lazy model loading keeps startup instant and RAM usage low until a job arrives.
    print("AI Translation System Ready (models load lazily on first request).")


@app.post("/translate")
async def translate_audio(
    file: UploadFile = File(...),
    target_lang: str = Form("ta"),
    mode: str = Form("auto"),
    speed_profile: str = Form("auto"),
):
    """
    Main endpoint for timing-accurate audio translation & dubbing.
    Optional parameters:
      - mode: 'auto' | 'speech' | 'song'
      - speed_profile: 'auto' | 'fast' | 'balanced' | 'accurate'
    """
    if target_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {target_lang}. Supported: {list(SUPPORTED_LANGUAGES.keys())}",
        )

    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "speech", "song"):
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")

    speed_profile = (speed_profile or "auto").strip().lower()
    if speed_profile != "auto" and speed_profile not in PERFORMANCE_PROFILES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported speed_profile: {speed_profile}. Use auto, fast, balanced, or accurate.",
        )

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    safe_name = os.path.basename(file.filename)
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    input_path = os.path.join(UPLOADS_DIR, unique_name)

    try:
        with open(input_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        file_size = os.path.getsize(input_path)

        # Decode & validate ONCE (reused by STT and emotion analysis)
        loop = asyncio.get_running_loop()
        t_dec = time.perf_counter()
        is_valid, error_msg, audio_type, decoded_audio, duration = await loop.run_in_executor(
            None, audio_utils.inspect_audio_file, input_path, file_size, mode
        )
        decode_seconds = time.perf_counter() - t_dec

        if not is_valid:
            if os.path.exists(input_path):
                os.remove(input_path)
            raise HTTPException(status_code=400, detail=f"Invalid audio file: {error_msg}")

        print(
            f"Processing {safe_name} (type={audio_type}, profile={speed_profile}, "
            f"dur={duration:.2f}s) -> {target_lang}"
        )

        if audio_type == "song":
            # Free speech-buffer copy before Demucs runs to reduce peak RAM
            decoded_audio = None
            final_output_path, processed_segments, metadata = await pipeline_manager.process_song(
                input_path,
                target_lang,
                speed_profile=speed_profile,
                total_duration=duration,
            )
        else:
            final_output_path, processed_segments, metadata = await pipeline_manager.process_audio_file(
                input_path,
                target_lang,
                speed_profile=speed_profile,
                preloaded_audio=decoded_audio,
                total_duration=duration,
                decode_seconds=decode_seconds,
            )
            decoded_audio = None

        output_filename = os.path.basename(final_output_path)
        job_id = metadata["job_id"]

        job_sessions[job_id] = {
            "segments": processed_segments,
            "metadata": metadata,
            "audio_type": audio_type,
            "target_lang": target_lang,
            "final_output": final_output_path,
        }

        return {
            "status": "success",
            "job_id": job_id,
            "audio_url": f"/outputs/{output_filename}",
            "original_file": safe_name,
            "audio_type": audio_type,
            "segments": [_serialize_segment_public(s) for s in processed_segments],
            "metadata": metadata,
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Pipeline Error: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
    finally:
        # Remove uploaded temp input once processing finishes so disk stays clean
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except OSError:
                pass


@app.get("/lyrics/{job_id}")
async def get_lyrics(job_id: str):
    """Get original and translated segment details for a job."""
    if job_id not in job_sessions:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_sessions[job_id]
    lyrics = []
    for idx, seg in enumerate(job["segments"]):
        lyrics.append(
            {
                "segment_id": idx,
                "start": seg["start"],
                "end": seg["end"],
                "duration": round(seg["end"] - seg["start"], 3),
                "aligned_duration": seg.get("aligned_duration", round(seg["end"] - seg["start"], 3)),
                "gaps_matched": seg.get("gaps_matched", 0),
                "original_text": seg.get("original_text", ""),
                "translated_text": seg.get("translated_text", ""),
                "emotion": seg.get("emotion", "neutral"),
                "gender": seg.get("gender", "male"),
                "age_group": seg.get("age_group", "adult"),
                "voice_profile": seg.get("voice_profile", "male_adult_neutral"),
            }
        )

    return {
        "job_id": job_id,
        "audio_type": job["audio_type"],
        "target_language": job["target_lang"],
        "lyrics": lyrics,
    }


@app.post("/edit-segment/{job_id}")
async def edit_segment(job_id: str, segment_id: int, new_translated_text: str = Form(...)):
    """Edit translated text for a specific segment (marks it for TTS on rebuild)."""
    if job_id not in job_sessions:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_sessions[job_id]
    if segment_id < 0 or segment_id >= len(job["segments"]):
        raise HTTPException(status_code=400, detail=f"Invalid segment ID: {segment_id}")

    segment = job["segments"][segment_id]
    cleaned = new_translated_text.strip()
    if cleaned and cleaned != segment.get("translated_text", ""):
        segment["translated_text"] = cleaned
        segment["needs_tts"] = True

    return {
        "status": "success",
        "segment_id": segment_id,
        "translated_text": segment["translated_text"],
    }


@app.post("/regenerate-segment/{job_id}")
async def regenerate_segment(
    job_id: str,
    segment_id: int = Form(...),
    gender: str = Form("male"),
    age_group: str = Form("adult"),
):
    """Regenerate audio for a segment with a different voice profile."""
    if job_id not in job_sessions:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = job_sessions[job_id]
    if segment_id < 0 or segment_id >= len(job["segments"]):
        raise HTTPException(status_code=400, detail=f"Invalid segment ID: {segment_id}")

    try:
        segment = job["segments"][segment_id]
        target_lang = job["target_lang"]
        emotion_name = segment.get("emotion", "neutral")
        profile_map = f"{gender}_{age_group}_{emotion_name}"

        if target_lang not in LANGUAGE_VOICE_MAPS:
            raise HTTPException(status_code=400, detail=f"Language {target_lang} not supported")

        voices = LANGUAGE_VOICE_MAPS[target_lang]
        if profile_map not in voices:
            profile_map = f"{gender}_{age_group}_neutral"
        if profile_map not in voices:
            profile_map = next(iter(voices.keys()))

        output_path = os.path.join(OUTPUTS_DIR, f"{job_id}_seg_{segment_id}_regenerated.mp3")
        from .translator import optimize_for_speech

        optimized_text = optimize_for_speech(segment["translated_text"])
        _, word_boundaries = await tts.generate_speech_with_boundaries_async(
            optimized_text, profile_map, output_path, lang=target_lang
        )

        segment["voice_profile"] = profile_map
        segment["gender"] = gender
        segment["age_group"] = age_group
        segment["raw_tts_path"] = output_path
        segment["word_boundaries"] = word_boundaries
        segment["needs_tts"] = False

        return {
            "status": "success",
            "segment_id": segment_id,
            "voice_profile": profile_map,
            "gender": gender,
            "age_group": age_group,
            "audio_path": f"/outputs/{os.path.basename(output_path)}",
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Regenerate failed: {e}")
        raise HTTPException(status_code=500, detail=f"Regeneration failed: {str(e)}")


@app.post("/rebuild-audio/{job_id}")
async def rebuild_audio(job_id: str):
    """Rebuild the final exact-duration audio after editing or regenerating segments."""
    if job_id not in job_sessions:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    try:
        job = job_sessions[job_id]
        final_output = await pipeline_manager.rebuild_job_audio(job_id, job)
        return {
            "status": "success",
            "job_id": job_id,
            "audio_url": f"/outputs/{os.path.basename(final_output)}",
            "metadata": job.get("metadata", {}),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rebuild failed: {str(e)}")


# Serve Outputs and Frontend
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
app.mount("/", StaticFiles(directory=ROOT_DIR, html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
