import asyncio
import gc
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import aiohttp
import numpy as np

from . import aligner
from . import audio_utils
from . import emotion
from . import stt
from . import translator
from . import tts
from . import vocal_separator
from .config import (
    CPU_THREADS,
    INTRA_WORD_GAP_MIN,
    MAX_PARALLEL_TTS,
    OUTPUTS_DIR,
    SAMPLE_RATE,
    TTS_RETRY_COUNT,
    resolve_performance_profile,
)


def _is_marker_text(text: str) -> bool:
    stripped = (text or "").strip()
    return not stripped or (stripped.startswith("[") and stripped.endswith("]"))


class PipelineManager:
    def __init__(self):
        self.temp_dir = os.path.join(OUTPUTS_DIR, "temp")
        os.makedirs(self.temp_dir, exist_ok=True)
        # Dedicated small executor for CPU-bound FFmpeg alignment work
        self._align_workers = max(1, min(4, CPU_THREADS))
        self._align_executor = ThreadPoolExecutor(max_workers=self._align_workers)

    def _job_temp_dir(self, job_id: str) -> str:
        path = os.path.join(self.temp_dir, job_id)
        os.makedirs(path, exist_ok=True)
        return path

    def _clamp_segment_bounds(self, segments: list, total_duration: float) -> list:
        """
        Ensure segments are time-ordered, non-overlapping, and strictly within
        [0, total_duration], preserving refined word lists.
        """
        valid = []
        for seg in segments:
            text = (seg.get("translated_text") or seg.get("text") or "").strip()
            if _is_marker_text(text):
                continue
            start = max(0.0, min(total_duration, float(seg["start"])))
            end = max(start, min(total_duration, float(seg["end"])))
            if end - start < 0.05:
                continue
            valid.append({**seg, "start": start, "end": end})

        valid.sort(key=lambda s: s["start"])
        for i in range(len(valid) - 1):
            if valid[i]["end"] > valid[i + 1]["start"]:
                valid[i]["end"] = valid[i + 1]["start"]
        return [s for s in valid if s["end"] - s["start"] >= 0.05]

    async def _synthesize_and_align_segment(
        self,
        idx: int,
        text: str,
        voice_profile: str,
        raw_tts_path: str,
        target_lang: str,
        features: dict,
        segment: dict,
        output_sr: int,
        loop: asyncio.AbstractEventLoop,
        connector=None,
        rate_retry: bool = False,
        existing_tts_path: str = None,
        existing_word_boundaries: list = None,
    ):
        """
        Generate (or reuse) Edge TTS speech with WordBoundary timestamps, then
        align exact duration and internal word/clause gaps via FFmpeg atempo +
        valley-snapped silence placement.
        """
        seg_start = float(segment["start"])
        seg_end = float(segment["end"])
        target_duration = max(0.05, seg_end - seg_start)
        source_words = segment.get("words") or []
        gap_info = aligner.extract_word_gaps(
            source_words, seg_start, seg_end, min_gap=INTRA_WORD_GAP_MIN
        )
        emotion_offset, _ = tts.emotion_rate_pitch_offsets(voice_profile)
        initial_rate = aligner.estimate_tts_rate_percent(
            text,
            gap_info["active_speech_duration"],
            lang=target_lang,
            emotion_offset=emotion_offset,
        )

        reuse_tts = existing_tts_path is not None and os.path.isfile(existing_tts_path)
        if reuse_tts:
            tts_path = existing_tts_path
            word_boundaries = list(existing_word_boundaries or [])
        else:
            for attempt in range(TTS_RETRY_COUNT):
                try:
                    tts_path, word_boundaries = await tts.generate_speech_with_boundaries_async(
                        text,
                        voice_profile,
                        raw_tts_path,
                        lang=target_lang,
                        rate_override=initial_rate,
                        connector=connector,
                    )
                    break
                except Exception as e:
                    if attempt < TTS_RETRY_COUNT - 1:
                        print(f"Segment {idx} TTS failed (attempt {attempt + 1}): {e}")
                        await asyncio.sleep(2 ** attempt)
                    else:
                        raise

        # Decode TTS output straight at output_sr (zero resampling for 24kHz)
        tts_audio = await loop.run_in_executor(
            self._align_executor, audio_utils.decode_audio_ffmpeg, tts_path, output_sr, True
        )

        # Optional single corrective TTS pass in 'accurate' mode when duration is >30% off
        if rate_retry and not reuse_tts and len(tts_audio) > 0:
            trimmed_tmp, _, _ = audio_utils.trim_silence(tts_audio, output_sr)
            raw_active = len(trimmed_tmp) / float(output_sr)
            target_active = max(0.1, gap_info["active_speech_duration"])
            ratio = raw_active / target_active
            if ratio > 1.32 or ratio < 0.72:
                try:
                    cur_pct = int(initial_rate.replace("%", ""))
                except ValueError:
                    cur_pct = 0
                corrected_pct = int(round((1.0 + cur_pct / 100.0) * ratio * 100.0 - 100.0))
                corrected_pct = max(-35, min(50, corrected_pct))
                corrected_rate = f"{corrected_pct:+d}%"
                try:
                    tts_path, word_boundaries = await tts.generate_speech_with_boundaries_async(
                        text,
                        voice_profile,
                        raw_tts_path,
                        lang=target_lang,
                        rate_override=corrected_rate,
                        connector=connector,
                    )
                    tts_audio = await loop.run_in_executor(
                        self._align_executor, audio_utils.decode_audio_ffmpeg, tts_path, output_sr, True
                    )
                except Exception as retry_err:
                    print(f"Segment {idx} corrective TTS pass skipped: {retry_err}")

        aligned_audio, align_stats = await loop.run_in_executor(
            self._align_executor,
            aligner.align_segment_audio,
            tts_audio,
            target_duration,
            output_sr,
            word_boundaries,
            source_words,
            seg_start,
            seg_end,
        )

        seg_metadata = {
            "start": round(seg_start, 3),
            "end": round(seg_end, 3),
            "duration": round(target_duration, 3),
            "aligned_duration": align_stats["aligned_duration"],
            "raw_tts_duration": align_stats["raw_tts_duration"],
            "gaps_matched": align_stats["gaps_matched"],
            "tempo_factor": align_stats["tempo_factor"],
            "emotion": features["emotion"],
            "gender": features["gender"],
            "age_group": features["age"],
            "voice_profile": voice_profile,
            "original_text": segment.get("original_text", segment.get("text", "")),
            "source_index": idx,
            "translated_text": segment.get("translated_text", ""),
            "words": source_words,
            "word_boundaries": word_boundaries,
            "raw_tts_path": tts_path,
            "needs_tts": False,
        }
        return aligned_audio, seg_metadata

    def assemble_timeline(self, aligned_items: list, total_duration: float, output_sr: int) -> np.ndarray:
        """
        Place every aligned segment at its exact start timestamp on a zero-filled
        timeline of exact length round(total_duration * output_sr).
        O(N) memory, sample-exact inter-segment gaps and total duration.
        """
        total_samples = max(1, int(round(total_duration * output_sr)))
        timeline = np.zeros(total_samples, dtype=np.float32)

        for seg_meta, audio_arr in aligned_items:
            if audio_arr is None or len(audio_arr) == 0:
                continue
            start_sample = max(0, int(round(float(seg_meta["start"]) * output_sr)))
            if start_sample >= total_samples:
                continue
            end_sample = min(total_samples, start_sample + len(audio_arr))
            copy_len = end_sample - start_sample
            if copy_len <= 0:
                continue
            # Mix additively to prevent clicks if boundaries touch by 1 sample
            timeline[start_sample:end_sample] += audio_arr[:copy_len]

        peak = float(np.max(np.abs(timeline)))
        if peak > 0.99:
            timeline *= 0.98 / peak
        return timeline

    def merge_audio_segments(self, segment_paths, output_path):
        """
        Backward-compatible sequential merge helper (replaces O(N^2) pydub concat
        with linear NumPy concatenation and single-pass FFmpeg export).
        """
        if not segment_paths:
            raise ValueError("No segments to merge")

        arrays = []
        sr = SAMPLE_RATE
        for p in segment_paths:
            if os.path.exists(p):
                arrays.append(audio_utils.decode_audio_ffmpeg(p, sr=sr, mono=True))
        if not arrays:
            raise ValueError("Combined audio has zero duration")

        combined = np.concatenate(arrays)
        if combined.size == 0:
            raise ValueError("Combined audio has zero duration")
        audio_utils.encode_audio_ffmpeg(combined, output_path, sr=sr, bitrate="128k")
        print(f"Merged audio saved to {output_path}")
        return output_path

    async def process_audio_file(
        self,
        input_path,
        target_lang="ta",
        speed_profile="auto",
        preloaded_audio=None,
        total_duration=None,
        decode_seconds=0.0,
    ):
        """
        Execute the timing-accurate, low-end-optimized speech dubbing pipeline.
        Returns: (final_output_path, processed_segments, metadata)
        """
        job_id = str(uuid.uuid4())
        t_job_start = time.perf_counter()
        profile_cfg = resolve_performance_profile(speed_profile)
        whisper_model = profile_cfg["whisper_model"]
        output_sr = int(profile_cfg["output_sr"])
        mp3_bitrate = profile_cfg["mp3_bitrate"]
        max_parallel_tts = int(profile_cfg.get("max_parallel_tts", MAX_PARALLEL_TTS))
        rate_retry = bool(profile_cfg.get("edge_tts_rate_retry", False))
        job_temp = self._job_temp_dir(job_id)
        failed_segments = []

        print(
            f"Starting Job {job_id} (profile={profile_cfg['profile_name']}, "
            f"model={whisper_model}, sr={output_sr}Hz)"
        )

        try:
            loop = asyncio.get_running_loop()

            # 1. Reuse pre-decoded audio (zero duplicate FFmpeg decode)
            t0 = time.perf_counter()
            if preloaded_audio is None:
                full_audio_data = await loop.run_in_executor(
                    None, audio_utils.decode_audio_ffmpeg, input_path, SAMPLE_RATE, True
                )
                decode_seconds = time.perf_counter() - t0
            else:
                full_audio_data = preloaded_audio

            if total_duration is None:
                total_duration = len(full_audio_data) / float(SAMPLE_RATE)

            # 2. Word-timestamped STT (single-pass greedy + RMS refinement)
            print("[1/4] Transcribing audio with word-level timing...")
            t_stt = time.perf_counter()
            transcription_result = await loop.run_in_executor(
                None,
                lambda: stt.transcribe_full_audio(
                    input_path,
                    model_name=whisper_model,
                    audio_array=full_audio_data,
                    total_duration=total_duration,
                ),
            )
            stt_s = time.perf_counter() - t_stt
            raw_segments = transcription_result["segments"]
            print(f"Found {len(raw_segments)} word-aligned segments in {stt_s:.2f}s")

            if not raw_segments:
                # Pure silence/no speech -> produce exact-duration silent output cleanly
                timeline = np.zeros(max(1, int(round(total_duration * output_sr))), dtype=np.float32)
                final_output_path = os.path.join(OUTPUTS_DIR, f"{job_id}_final.mp3")
                await loop.run_in_executor(
                    self._align_executor,
                    audio_utils.encode_audio_ffmpeg,
                    timeline,
                    final_output_path,
                    output_sr,
                    mp3_bitrate,
                )
                metadata = self._build_metadata(
                    job_id, input_path, final_output_path, target_lang,
                    0, 0, [], transcription_result.get("language", "unknown"),
                    total_duration, final_output_path, profile_cfg, 0,
                    {"decode_s": round(decode_seconds, 2), "stt_s": round(stt_s, 2),
                     "translate_s": 0.0, "tts_align_s": 0.0, "merge_s": 0.0,
                     "total_s": round(time.perf_counter() - t_job_start, 2)},
                    audio_type="speech",
                )
                return final_output_path, [], metadata

            # 3. Deduplicated concurrent translation
            print("[2/4] Translating segments...")
            t_tr = time.perf_counter()
            translated_segments = await loop.run_in_executor(
                None,
                translator.translate_segments_in_context,
                raw_segments,
                target_lang,
                transcription_result.get("language", "auto"),
            )
            translate_s = time.perf_counter() - t_tr

            # Clamp strictly so segments never overlap or include [Instrumental] placeholders
            speech_segments = self._clamp_segment_bounds(translated_segments, total_duration)
            if not speech_segments:
                raise RuntimeError("No translatable speech segments found")

            # 4. Fast synchronous pure-NumPy emotion detection + parallel TTS & alignment
            print(f"[3/4] Synthesizing & aligning {len(speech_segments)} segments in parallel...")
            t_tts = time.perf_counter()
            tts_semaphore = asyncio.Semaphore(max_parallel_tts)
            connector = aiohttp.TCPConnector(limit=max_parallel_tts)
            tasks = []

            async def _run_segment(idx, opt_text, voice_profile, raw_path, features, seg):
                async with tts_semaphore:
                    return await self._synthesize_and_align_segment(
                        idx,
                        opt_text,
                        voice_profile,
                        raw_path,
                        target_lang,
                        features,
                        seg,
                        output_sr,
                        loop,
                        connector=connector,
                        rate_retry=rate_retry,
                    )

            for i, seg in enumerate(speech_segments):
                seg_audio = audio_utils.split_segment(
                    full_audio_data, seg["start"] * 1000.0, seg["end"] * 1000.0, sr=SAMPLE_RATE
                )
                features = emotion.detect_segment_emotion(seg_audio, sr=SAMPLE_RATE)
                voice_profile = emotion.get_character_voice_profile(features, lang=target_lang)
                opt_text = translator.optimize_for_speech(seg["translated_text"])
                raw_path = os.path.join(job_temp, f"seg_{i}.mp3")
                tasks.append(_run_segment(i, opt_text, voice_profile, raw_path, features, seg))

            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                await connector.close()
            tts_align_s = time.perf_counter() - t_tts

            aligned_items = []
            metadata_segments = []
            total_gaps_matched = 0
            for i, res in enumerate(results):
                if isinstance(res, Exception):
                    print(f"Segment {i} failed: {res}")
                    failed_segments.append(i)
                else:
                    aligned_audio, seg_meta = res
                    aligned_items.append((seg_meta, aligned_audio))
                    metadata_segments.append(seg_meta)
                    total_gaps_matched += int(seg_meta.get("gaps_matched", 0))

            if not aligned_items:
                raise RuntimeError("All segments failed TTS generation")

            # 5. Exact timeline assembly & single-pass FFmpeg export
            print("[4/4] Assembling exact-duration timeline...")
            t_merge = time.perf_counter()
            timeline = self.assemble_timeline(aligned_items, total_duration, output_sr)
            final_output_path = os.path.join(OUTPUTS_DIR, f"{job_id}_final.mp3")
            await loop.run_in_executor(
                self._align_executor,
                audio_utils.encode_audio_ffmpeg,
                timeline,
                final_output_path,
                output_sr,
                mp3_bitrate,
            )
            merge_s = time.perf_counter() - t_merge

            # Release big decoded buffer promptly on low-RAM devices
            del full_audio_data, timeline, aligned_items
            if profile_cfg["profile_name"] == "fast":
                gc.collect()

            total_s = time.perf_counter() - t_job_start
            stage_timings = {
                "decode_s": round(decode_seconds, 2),
                "stt_s": round(stt_s, 2),
                "translate_s": round(translate_s, 2),
                "tts_align_s": round(tts_align_s, 2),
                "merge_s": round(merge_s, 2),
                "total_s": round(total_s, 2),
            }
            metadata = self._build_metadata(
                job_id,
                input_path,
                final_output_path,
                target_lang,
                len(speech_segments),
                len(metadata_segments),
                failed_segments,
                transcription_result.get("language", "unknown"),
                total_duration,
                final_output_path,
                profile_cfg,
                total_gaps_matched,
                stage_timings,
                audio_type="speech",
            )
            self._save_metadata(job_id, metadata)
            print(
                f"Job {job_id} completed in {total_s:.2f}s "
                f"(orig={metadata['original_duration']:.2f}s, "
                f"out={metadata['output_duration']:.2f}s, "
                f"drift={metadata['duration_error_ms']:+.1f}ms, "
                f"gaps_matched={total_gaps_matched})"
            )
            return final_output_path, metadata_segments, metadata

        except Exception as e:
            print(f"Pipeline failed: {e}")
            import traceback

            traceback.print_exc()
            shutil.rmtree(job_temp, ignore_errors=True)
            raise

    async def process_song(
        self,
        input_path,
        target_lang="ta",
        speed_profile="auto",
        total_duration=None,
    ):
        """
        Process songs by separating vocals, translating with word-exact timing,
        aligning onto an exact-length vocal stem (silence in instrumental breaks,
        zero vocal bleed), and remixing with the full original stereo instrumental.
        """
        job_id = str(uuid.uuid4())
        t_job_start = time.perf_counter()
        profile_cfg = resolve_performance_profile(speed_profile)
        whisper_model = profile_cfg["whisper_model"]
        output_sr = int(profile_cfg["output_sr"])
        mp3_bitrate = profile_cfg["mp3_bitrate"]
        max_parallel_tts = int(profile_cfg.get("max_parallel_tts", MAX_PARALLEL_TTS))
        rate_retry = bool(profile_cfg.get("edge_tts_rate_retry", False))
        job_temp = self._job_temp_dir(job_id)
        sep_dir = os.path.join(job_temp, "separated")
        vocals_path = None
        music_path = None
        translated_vocals_path = os.path.join(job_temp, "translated_vocals.wav")

        print(
            f"Starting Song Job {job_id} (profile={profile_cfg['profile_name']}, "
            f"model={whisper_model})"
        )

        try:
            loop = asyncio.get_running_loop()

            if total_duration is None:
                total_duration = await loop.run_in_executor(
                    None, audio_utils.probe_audio_duration, input_path
                )

            # 1. Vocal Separation (optimized Demucs settings)
            print("[1/5] Separating vocals from instrumental...")
            t_sep = time.perf_counter()
            vocals_path, music_path = await loop.run_in_executor(
                None,
                vocal_separator.separate_vocals_demucs,
                input_path,
                sep_dir,
                profile_cfg,
                total_duration,
            )
            sep_s = time.perf_counter() - t_sep

            # Decode isolated vocals ONCE and reuse for STT + emotion
            t_dec = time.perf_counter()
            vocals_audio = await loop.run_in_executor(
                None, audio_utils.decode_audio_ffmpeg, vocals_path, SAMPLE_RATE, True
            )
            decode_s = time.perf_counter() - t_dec
            if vocals_audio.size > 0:
                total_duration = len(vocals_audio) / float(SAMPLE_RATE)

            # 2. Word-aligned vocal transcription
            print("[2/5] Transcribing vocals with word-level timing...")
            t_stt = time.perf_counter()
            transcription_result = await loop.run_in_executor(
                None,
                lambda: stt.transcribe_full_audio(
                    vocals_path,
                    model_name=whisper_model,
                    audio_array=vocals_audio,
                    total_duration=total_duration,
                ),
            )
            stt_s = time.perf_counter() - t_stt
            raw_segments = transcription_result["segments"]
            print(f"Found {len(raw_segments)} vocal segments in {stt_s:.2f}s")

            # 3. Deduplicated concurrent translation
            print("[3/5] Translating vocal lyrics...")
            t_tr = time.perf_counter()
            translated_segments = await loop.run_in_executor(
                None,
                translator.translate_segments_in_context,
                raw_segments,
                target_lang,
                transcription_result.get("language", "auto"),
            )
            translate_s = time.perf_counter() - t_tr
            vocal_segments = self._clamp_segment_bounds(translated_segments, total_duration)

            if not vocal_segments:
                raise RuntimeError("No vocal segments detected in song")

            # 4. Fast emotion + parallel TTS + exact alignment
            print(f"[4/5] Generating & aligning {len(vocal_segments)} vocal segments...")
            t_tts = time.perf_counter()
            tts_semaphore = asyncio.Semaphore(max_parallel_tts)
            connector = aiohttp.TCPConnector(limit=max_parallel_tts)
            tasks = []

            async def _run_vocal(idx, opt_text, voice_profile, raw_path, features, seg):
                async with tts_semaphore:
                    return await self._synthesize_and_align_segment(
                        idx,
                        opt_text,
                        voice_profile,
                        raw_path,
                        target_lang,
                        features,
                        seg,
                        output_sr,
                        loop,
                        connector=connector,
                        rate_retry=rate_retry,
                    )

            for i, seg in enumerate(vocal_segments):
                seg_audio = audio_utils.split_segment(
                    vocals_audio, seg["start"] * 1000.0, seg["end"] * 1000.0, sr=SAMPLE_RATE
                )
                features = emotion.detect_segment_emotion(seg_audio, sr=SAMPLE_RATE)
                voice_profile = emotion.get_character_voice_profile(features, lang=target_lang)
                opt_text = translator.optimize_for_speech(seg["translated_text"])
                raw_path = os.path.join(job_temp, f"seg_{i}.mp3")
                tasks.append(_run_vocal(i, opt_text, voice_profile, raw_path, features, seg))

            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                await connector.close()
            tts_align_s = time.perf_counter() - t_tts

            aligned_items = []
            metadata_segments = []
            failed_segments = []
            total_gaps_matched = 0
            for i, res in enumerate(results):
                if isinstance(res, Exception):
                    print(f"Vocal segment {i} failed: {res}")
                    failed_segments.append(i)
                else:
                    aligned_audio, seg_meta = res
                    aligned_items.append((seg_meta, aligned_audio))
                    metadata_segments.append(seg_meta)
                    total_gaps_matched += int(seg_meta.get("gaps_matched", 0))

            if not aligned_items:
                raise RuntimeError("All vocal segments failed TTS generation")

            # 5. Exact-duration vocal stem (silence during instrumental breaks) + stereo remix
            print("[5/5] Assembling vocal stem and remixing with original stereo music...")
            t_merge = time.perf_counter()
            vocal_timeline = self.assemble_timeline(aligned_items, total_duration, output_sr)
            await loop.run_in_executor(
                self._align_executor,
                audio_utils.encode_audio_ffmpeg,
                vocal_timeline,
                translated_vocals_path,
                output_sr,
                mp3_bitrate,
            )

            final_output_path = os.path.join(OUTPUTS_DIR, f"{job_id}_final.mp3")
            await loop.run_in_executor(
                None,
                lambda: vocal_separator.remix_audio(
                    translated_vocals_path,
                    music_path,
                    final_output_path,
                    vocal_level=0.75,
                    music_level=0.45,
                    target_duration=total_duration,
                    bitrate=mp3_bitrate,
                ),
            )
            merge_s = time.perf_counter() - t_merge

            # Clean up bulky separation files immediately to save disk & RAM
            shutil.rmtree(sep_dir, ignore_errors=True)
            if os.path.exists(translated_vocals_path):
                try:
                    os.remove(translated_vocals_path)
                except OSError:
                    pass
            del vocals_audio, vocal_timeline, aligned_items
            gc.collect()

            total_s = time.perf_counter() - t_job_start
            stage_timings = {
                "separate_s": round(sep_s, 2),
                "decode_s": round(decode_s, 2),
                "stt_s": round(stt_s, 2),
                "translate_s": round(translate_s, 2),
                "tts_align_s": round(tts_align_s, 2),
                "merge_s": round(merge_s, 2),
                "total_s": round(total_s, 2),
            }
            metadata = self._build_metadata(
                job_id,
                input_path,
                final_output_path,
                target_lang,
                len(vocal_segments),
                len(metadata_segments),
                failed_segments,
                transcription_result.get("language", "unknown"),
                total_duration,
                final_output_path,
                profile_cfg,
                total_gaps_matched,
                stage_timings,
                audio_type="song",
            )
            self._save_metadata(job_id, metadata)
            print(
                f"Song Job {job_id} completed in {total_s:.2f}s "
                f"(orig={metadata['original_duration']:.2f}s, "
                f"out={metadata['output_duration']:.2f}s, "
                f"drift={metadata['duration_error_ms']:+.1f}ms)"
            )
            return final_output_path, metadata_segments, metadata

        except Exception as e:
            print(f"Song processing failed: {e}")
            import traceback

            traceback.print_exc()
            shutil.rmtree(job_temp, ignore_errors=True)
            raise

    async def rebuild_job_audio(self, job_id: str, job_session: dict) -> str:
        """
        Rebuild the final exact-duration audio after editing segment text or
        regenerating voice profiles. Only re-synthesizes modified segments.
        """
        if job_session.get("audio_type") == "song":
            raise ValueError(
                "Rebuilding edited song segments is not supported after cleanup; "
                "please re-translate the song with the desired settings."
            )
        segments = job_session.get("segments") or []
        metadata = job_session.get("metadata") or {}
        target_lang = job_session.get("target_lang", "ta")
        total_duration = float(metadata.get("original_duration") or 0.0)
        if not segments:
            raise ValueError("No segments available to rebuild")
        if total_duration <= 0:
            total_duration = max(float(s["end"]) for s in segments)

        profile_name = metadata.get("performance_profile", "balanced")
        profile_cfg = resolve_performance_profile(profile_name)
        output_sr = int(profile_cfg["output_sr"])
        mp3_bitrate = profile_cfg["mp3_bitrate"]
        job_temp = self._job_temp_dir(job_id)
        loop = asyncio.get_running_loop()

        tts_semaphore = asyncio.Semaphore(int(profile_cfg.get("max_parallel_tts", MAX_PARALLEL_TTS)))
        connector = aiohttp.TCPConnector(limit=MAX_PARALLEL_TTS)
        tasks = []

        async def _rebuild_seg(i, seg):
            async with tts_semaphore:
                opt_text = translator.optimize_for_speech(seg.get("translated_text", ""))
                if not opt_text:
                    return np.zeros(0, dtype=np.float32), seg
                voice_profile = seg.get("voice_profile", "male_adult_neutral")
                features = {
                    "emotion": seg.get("emotion", "neutral"),
                    "gender": seg.get("gender", "male"),
                    "age": seg.get("age_group", "adult"),
                }
                # Failed segments are omitted from the editor, so its row number
                # can belong to a different line in the original TTS cache.
                source_index = seg.get("source_index", i)
                raw_path = os.path.join(job_temp, f"seg_{source_index}.mp3")
                needs_tts = bool(seg.get("needs_tts", False))
                existing_path = None if needs_tts else seg.get("raw_tts_path")
                existing_wb = None if needs_tts else seg.get("word_boundaries")
                return await self._synthesize_and_align_segment(
                    source_index,
                    opt_text,
                    voice_profile,
                    raw_path,
                    target_lang,
                    features,
                    seg,
                    output_sr,
                    loop,
                    connector=connector,
                    existing_tts_path=existing_path,
                    existing_word_boundaries=existing_wb,
                )

        for i, seg in enumerate(segments):
            tasks.append(_rebuild_seg(i, seg))

        try:
            results = await asyncio.gather(*tasks)
        finally:
            await connector.close()

        aligned_items = [(meta, audio) for audio, meta in results]
        updated_segments = [meta for _, meta in results]
        timeline = self.assemble_timeline(aligned_items, total_duration, output_sr)

        final_output_path = os.path.join(OUTPUTS_DIR, f"{job_id}_final.mp3")
        await loop.run_in_executor(
            self._align_executor,
            audio_utils.encode_audio_ffmpeg,
            timeline,
            final_output_path,
            output_sr,
            mp3_bitrate,
        )

        out_duration = await loop.run_in_executor(
            None, audio_utils.probe_audio_duration, final_output_path
        )
        metadata["output_duration"] = round(out_duration, 3)
        metadata["duration_error_ms"] = round((out_duration - total_duration) * 1000.0, 1)
        metadata["gaps_matched"] = sum(int(s.get("gaps_matched", 0)) for s in updated_segments)
        job_session["segments"] = updated_segments
        job_session["final_output"] = final_output_path
        self._save_metadata(job_id, metadata)
        return final_output_path

    def _build_metadata(
        self,
        job_id,
        input_path,
        output_path,
        target_lang,
        total_segments,
        successful_segments,
        failed_segments,
        original_language,
        original_duration,
        final_output_path,
        profile_cfg,
        gaps_matched,
        stage_timings,
        audio_type="speech",
    ):
        try:
            out_dur = audio_utils.probe_audio_duration(final_output_path)
        except Exception:
            out_dur = original_duration

        metadata = {
            "job_id": job_id,
            "status": "success",
            "input_file": os.path.basename(input_path),
            "output_file": os.path.basename(output_path),
            "audio_type": audio_type,
            "target_language": target_lang,
            "original_language": original_language,
            "total_segments": total_segments,
            "successful_segments": successful_segments,
            "failed_segments": len(failed_segments),
            "processing_time_seconds": stage_timings["total_s"],
            "original_duration": round(float(original_duration), 3),
            "output_duration": round(float(out_dur), 3),
            "duration_error_ms": round((float(out_dur) - float(original_duration)) * 1000.0, 1),
            "gaps_matched": int(gaps_matched),
            "performance_profile": profile_cfg["profile_name"],
            "whisper_model": profile_cfg["whisper_model"],
            "stage_timings": stage_timings,
        }
        if failed_segments:
            metadata["failed_segment_indices"] = failed_segments
        return metadata

    def _save_metadata(self, job_id: str, metadata: dict):
        metadata_path = os.path.join(OUTPUTS_DIR, f"{job_id}_metadata.json")
        try:
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
        except OSError as e:
            print(f"Warning: could not save metadata for {job_id}: {e}")


pipeline_manager = PipelineManager()
