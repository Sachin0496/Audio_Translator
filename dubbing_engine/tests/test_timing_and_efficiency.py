import asyncio
import os
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
import soundfile as sf

from backend import (
    aligner,
    audio_utils,
    config,
    emotion,
    manager,
    stt,
    translator,
    vocal_separator,
)


def _tone_burst(sr: int, duration_s: float, freq: float = 180.0, amp: float = 0.4) -> np.ndarray:
    n = max(1, int(round(sr * duration_s)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = amp * np.sin(2.0 * np.pi * freq * t).astype(np.float32)
    return audio_utils.apply_edge_fades(wave, sr, fade_ms=8.0)


def _find_silence_spans(audio: np.ndarray, sr: int, thresh: float = 0.02, min_dur_s: float = 0.08):
    rms, hop = audio_utils.compute_frame_rms(audio, sr, hop_ms=10.0, win_ms=20.0)
    silent = rms < thresh
    spans = []
    start = None
    for i, flag in enumerate(silent):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            dur = (i - start) * hop / float(sr)
            if dur >= min_dur_s:
                spans.append((start * hop / float(sr), i * hop / float(sr), dur))
            start = None
    if start is not None:
        dur = (len(silent) - start) * hop / float(sr)
        if dur >= min_dur_s:
            spans.append((start * hop / float(sr), len(silent) * hop / float(sr), dur))
    return spans


class TimingAndEfficiencyTests(unittest.TestCase):
    def test_time_stretch_ffmpeg_moves_duration_in_correct_direction(self):
        sr = 16000
        wave = _tone_burst(sr, 2.0, freq=220.0)

        faster = audio_utils.time_stretch_ffmpeg(wave, 1.0, sr=sr)
        slower = audio_utils.time_stretch_ffmpeg(wave, 3.0, sr=sr)

        self.assertAlmostEqual(len(faster) / sr, 1.0, delta=0.06)
        self.assertAlmostEqual(len(slower) / sr, 3.0, delta=0.08)

    def test_time_stretch_ffmpeg_chains_beyond_2x(self):
        sr = 16000
        wave = _tone_burst(sr, 2.0, freq=200.0)
        stretched = audio_utils.time_stretch_ffmpeg(wave, 0.5, sr=sr, max_slow=0.25, max_fast=4.0)
        self.assertAlmostEqual(len(stretched) / sr, 0.5, delta=0.06)

    def test_trim_silence_and_refine_word_timestamps(self):
        sr = 16000
        # 0.50s lead silence + 0.40s word1 + 0.35s gap + 0.40s word2 + 0.45s tail silence
        audio = np.concatenate([
            np.zeros(int(0.50 * sr), dtype=np.float32),
            _tone_burst(sr, 0.40, freq=180.0),
            np.zeros(int(0.35 * sr), dtype=np.float32),
            _tone_burst(sr, 0.40, freq=200.0),
            np.zeros(int(0.45 * sr), dtype=np.float32),
        ])
        trimmed, s_idx, e_idx = audio_utils.trim_silence(audio, sr)
        self.assertAlmostEqual(s_idx / sr, 0.50, delta=0.04)
        self.assertAlmostEqual(e_idx / sr, 1.65, delta=0.04)
        self.assertGreater(len(trimmed), int(1.0 * sr))

        # Deliberately sloppy Whisper-style boundaries
        raw_words = [
            {"word": " hello", "start": 0.0, "end": 1.05},
            {"word": " world", "start": 1.05, "end": 2.10},
        ]
        refined = audio_utils.refine_word_timestamps(audio, raw_words, sr=sr)
        self.assertAlmostEqual(refined[0]["start"], 0.50, delta=0.05)
        self.assertAlmostEqual(refined[0]["end"], 0.90, delta=0.06)
        self.assertAlmostEqual(refined[1]["start"], 1.25, delta=0.06)
        self.assertAlmostEqual(refined[1]["end"], 1.65, delta=0.05)

    def test_refine_word_timestamps_never_collapses_existing_music_filled_gap(self):
        sr = 16000
        # Speech 0.0..1.0s, soft music bed 1.0..5.0s, speech 5.0..6.0s
        audio = np.concatenate([
            _tone_burst(sr, 1.0, freq=180.0, amp=0.3),
            _tone_burst(sr, 4.0, freq=440.0, amp=0.08),
            _tone_burst(sr, 1.0, freq=200.0, amp=0.3),
        ])
        raw_words = [
            {"word": " Work", "start": 0.2, "end": 1.0},
            {"word": " This", "start": 5.0, "end": 5.8},
        ]
        refined = audio_utils.refine_word_timestamps(audio, raw_words, sr=sr)
        # Must preserve (or widen) the 4.0s gap instead of collapsing it
        self.assertGreaterEqual(refined[1]["start"] - refined[0]["end"], 3.95)

    def test_align_segment_clones_exact_1to1_word_gaps(self):
        sr = 24000
        # Target TTS: 3 short words with small 0.06s natural gaps
        w1 = _tone_burst(sr, 0.35, freq=190.0)
        w2 = _tone_burst(sr, 0.35, freq=210.0)
        w3 = _tone_burst(sr, 0.35, freq=170.0)
        g_tts = np.zeros(int(0.06 * sr), dtype=np.float32)
        tts_audio = np.concatenate([
            np.zeros(int(0.15 * sr), dtype=np.float32),  # typical Edge TTS lead pad
            w1, g_tts, w2, g_tts, w3,
            np.zeros(int(0.25 * sr), dtype=np.float32),  # typical Edge TTS tail pad
        ])
        word_boundaries = [
            {"text": "வணக்கம்", "start": 0.15, "end": 0.50},
            {"text": "என்", "start": 0.56, "end": 0.91},
            {"text": "நண்பா", "start": 0.97, "end": 1.32},
        ]
        # Source audio: 3 words with explicit gaps of 0.25s and 0.40s (total=1.80s)
        source_words = [
            {"word": "Hello", "start": 1.00, "end": 1.35},
            {"word": "my", "start": 1.60, "end": 1.95},
            {"word": "friend", "start": 2.35, "end": 2.80},
        ]
        aligned, stats = aligner.align_segment_audio(
            tts_audio,
            target_duration=1.80,
            sr=sr,
            word_boundaries=word_boundaries,
            source_words=source_words,
            seg_start=1.00,
            seg_end=2.80,
        )
        self.assertEqual(len(aligned), int(round(1.80 * sr)))
        self.assertEqual(stats["gaps_matched"], 2)

        spans = _find_silence_spans(aligned, sr, thresh=0.02, min_dur_s=0.10)
        self.assertEqual(len(spans), 2, f"Expected 2 gaps, got {spans}")
        self.assertAlmostEqual(spans[0][2], 0.25, delta=0.05)
        self.assertAlmostEqual(spans[1][2], 0.40, delta=0.05)

    def test_align_segment_different_word_counts_and_no_boundaries(self):
        sr = 24000
        tts_audio = np.concatenate([
            _tone_burst(sr, 0.45, freq=180.0),
            np.zeros(int(0.05 * sr), dtype=np.float32),
            _tone_burst(sr, 0.55, freq=200.0),
        ])
        wb = [
            {"text": "ஆம்,", "start": 0.0, "end": 0.45},
            {"text": "சரிதான்", "start": 0.50, "end": 1.05},
        ]
        src_words = [
            {"word": "Yes,", "start": 0.0, "end": 0.40},
            {"word": "that", "start": 0.72, "end": 0.95},
            {"word": "is", "start": 0.96, "end": 1.10},
            {"word": "right", "start": 1.12, "end": 1.50},
        ]
        aligned, stats = aligner.align_segment_audio(
            tts_audio, target_duration=1.50, sr=sr,
            word_boundaries=wb, source_words=src_words, seg_start=0.0, seg_end=1.50,
        )
        self.assertEqual(len(aligned), int(round(1.50 * sr)))
        self.assertEqual(stats["gaps_matched"], 1)

        # Fallback without word boundaries
        aligned_fb, stats_fb = aligner.align_segment_audio(
            tts_audio, target_duration=1.50, sr=sr, word_boundaries=None, source_words=src_words
        )
        self.assertEqual(len(aligned_fb), int(round(1.50 * sr)))
        self.assertEqual(stats_fb["gaps_matched"], 0)

    def test_align_segment_very_short_tts_pads_instead_of_extreme_slowdown(self):
        sr = 24000
        short_tts = _tone_burst(sr, 0.30, freq=200.0)
        aligned, stats = aligner.align_segment_audio(short_tts, target_duration=2.50, sr=sr)
        self.assertEqual(len(aligned), int(round(2.50 * sr)))
        self.assertGreaterEqual(stats["tempo_factor"], config.MAX_TEMPO_SLOWDOWN - 0.01)

    def test_indic_rate_estimation_ignores_combining_marks(self):
        tamil_rate = aligner.estimate_tts_rate_percent("வணக்கம்", 1.0, lang="ta")
        self.assertTrue(tamil_rate.endswith("%"))
        pct = int(tamil_rate[:-1])
        self.assertGreaterEqual(pct, -25)
        self.assertLessEqual(pct, 35)

    def test_build_segments_from_words_splits_on_real_pauses(self):
        words = [
            {"word": " Hello", "start": 0.5, "end": 0.9},
            {"word": " there.", "start": 0.95, "end": 1.3},
            # 0.70s gap -> must split!
            {"word": " How", "start": 2.0, "end": 2.25},
            {"word": " are", "start": 2.28, "end": 2.45},
            {"word": " you?", "start": 2.48, "end": 2.8},
        ]
        segs = stt.build_segments_from_words(words, target_segment_duration=6.0, gap_split_threshold=0.45)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0]["start"], 0.5)
        self.assertAlmostEqual(segs[0]["end"], 1.3)
        self.assertAlmostEqual(segs[1]["start"], 2.0)
        self.assertAlmostEqual(segs[1]["end"], 2.8)
        self.assertEqual(len(segs[0]["words"]), 2)
        self.assertEqual(len(segs[1]["words"]), 3)

    def test_emotion_fast_numpy_f0_and_speed(self):
        sr = 16000
        male = _tone_burst(sr, 1.0, freq=120.0, amp=0.1)
        female = _tone_burst(sr, 1.0, freq=235.0, amp=0.1)
        t0 = time.perf_counter()
        m_feat = emotion.detect_segment_emotion(male, sr=sr)
        f_feat = emotion.detect_segment_emotion(female, sr=sr)
        dt = time.perf_counter() - t0
        self.assertAlmostEqual(m_feat["pitch"], 120.0, delta=10.0)
        self.assertEqual(m_feat["gender"], "male")
        self.assertAlmostEqual(f_feat["pitch"], 235.0, delta=15.0)
        self.assertEqual(f_feat["gender"], "female")
        self.assertLess(dt, 0.05)

    def test_translator_deduplicates_repeated_segments_and_skips_markers(self):
        calls = []

        class CountingGoogleTranslator:
            def __init__(self, source, target):
                self.target = target

            def translate(self, text):
                calls.append(text)
                return f"{self.target}:{text}"

        segs = [
            {"text": "chorus line", "start": 0, "end": 1},
            {"text": "[Instrumental Break]", "start": 1, "end": 2},
            {"text": "chorus line", "start": 2, "end": 3},
            {"text": "   ", "start": 3, "end": 3.5},
            {"text": "verse line", "start": 3.5, "end": 5},
        ]
        with patch.object(translator, "GoogleTranslator", CountingGoogleTranslator):
            out = translator.translate_segments_in_context(segs, "ta")

        self.assertEqual(sorted(calls), ["chorus line", "verse line"])
        self.assertEqual(
            [s["translated_text"] for s in out],
            ["ta:chorus line", "[Instrumental Break]", "ta:chorus line", "   ", "ta:verse line"],
        )

    def test_pipeline_end_to_end_exact_duration_and_rebuild(self):
        sr = 16000
        total_dur = 5.0
        source_audio = np.concatenate([
            np.zeros(int(0.8 * sr), dtype=np.float32),
            _tone_burst(sr, 1.0, freq=140.0, amp=0.2),
            np.zeros(int(1.2 * sr), dtype=np.float32),
            _tone_burst(sr, 1.2, freq=220.0, amp=0.2),
            np.zeros(int(0.8 * sr), dtype=np.float32),
        ])

        with tempfile.TemporaryDirectory() as tmp:
            input_wav = os.path.join(tmp, "input.wav")
            sf.write(input_wav, source_audio, sr)

            tts_calls = []

            async def fake_tts(text, voice_profile, output_path, lang="ta", rate_override=None, connector=None):
                tts_calls.append(text)
                clip = np.concatenate([
                    _tone_burst(24000, 0.4, freq=180.0),
                    np.zeros(int(0.05 * 24000), dtype=np.float32),
                    _tone_burst(24000, 0.4, freq=200.0),
                ])
                sf.write(output_path, clip, 24000)
                return output_path, [
                    {"text": "w1", "start": 0.0, "end": 0.4},
                    {"text": "w2", "start": 0.45, "end": 0.85},
                ]

            fake_transcription = {
                "text": "hello world goodbye now",
                "language": "en",
                "total_duration": total_dur,
                "segments": [
                    {
                        "text": "[Instrumental Intro]",
                        "start": 0.0,
                        "end": 0.8,
                        "words": [],
                    },
                    {
                        "text": "hello world",
                        "start": 0.8,
                        "end": 1.8,
                        "words": [
                            {"word": "hello", "start": 0.8, "end": 1.2},
                            {"word": "world", "start": 1.45, "end": 1.8},
                        ],
                    },
                    {
                        "text": "goodbye now",
                        "start": 3.0,
                        "end": 4.2,
                        "words": [
                            {"word": "goodbye", "start": 3.0, "end": 3.5},
                            {"word": "now", "start": 3.7, "end": 4.2},
                        ],
                    },
                ],
            }

            class FakeGoogle:
                def __init__(self, source, target):
                    self.target = target

                def translate(self, text):
                    return f"ta:{text}"

            mgr = manager.PipelineManager()
            with (
                patch.object(manager, "OUTPUTS_DIR", tmp),
                patch.object(mgr, "temp_dir", os.path.join(tmp, "temp")),
                patch.object(stt, "transcribe_full_audio", return_value=fake_transcription),
                patch.object(translator, "GoogleTranslator", FakeGoogle),
                patch.object(manager.tts, "generate_speech_with_boundaries_async", side_effect=fake_tts),
            ):
                os.makedirs(mgr.temp_dir, exist_ok=True)
                out_path, segs, meta = asyncio.run(
                    mgr.process_audio_file(
                        input_wav, target_lang="ta", speed_profile="fast",
                        preloaded_audio=source_audio, total_duration=total_dur,
                    )
                )
                self.assertTrue(os.path.exists(out_path))
                # Placeholder marker must NOT be sent to TTS
                self.assertTrue(all("[Instrumental" not in t for t in tts_calls))
                self.assertEqual(len(tts_calls), 2)
                self.assertEqual(meta["gaps_matched"], 2)
                self.assertLessEqual(abs(meta["duration_error_ms"]), 70.0)
                self.assertIn("stage_timings", meta)

                # Test real rebuild_job_audio only re-synthesizes edited segment
                tts_calls.clear()
                segs[0]["translated_text"] = "ta:edited line"
                segs[0]["needs_tts"] = True
                session = {"segments": segs, "metadata": meta, "target_lang": "ta", "audio_type": "speech"}
                rebuilt = asyncio.run(mgr.rebuild_job_audio(meta["job_id"], session))
                self.assertTrue(os.path.exists(rebuilt))
                self.assertEqual(tts_calls, ["ta:edited line"])
                with self.subTest("rebuild preserves the transcript for the lyrics editor"):
                    self.assertEqual(
                        [s["original_text"] for s in session["segments"]],
                        ["hello world", "goodbye now"],
                    )

                # An evicted cache entry should be regenerated, even without an edit.
                tts_calls.clear()
                os.remove(session["segments"][0]["raw_tts_path"])
                asyncio.run(mgr.rebuild_job_audio(meta["job_id"], session))
                self.assertEqual(tts_calls, ["ta:edited line"])

                # Song rebuild cleanly raises ValueError
                with self.assertRaises(ValueError):
                    asyncio.run(mgr.rebuild_job_audio(meta["job_id"], {**session, "audio_type": "song"}))

    def test_rebuild_after_partial_tts_failure_keeps_each_surviving_line(self):
        sr = 16000
        transcription = {
            "language": "en",
            "segments": [
                {"text": "unavailable", "start": 0.0, "end": 1.0},
                {"text": "keep", "start": 1.0, "end": 2.0},
                {"text": "replace", "start": 2.0, "end": 3.0},
            ],
        }

        async def synthesize(text, voice_profile, output_path, **kwargs):
            if text == "unavailable":
                raise RuntimeError("Simulated TTS outage")
            frequency = {"keep": 220, "replace": 330, "edited": 440}[text]
            sf.write(output_path, _tone_burst(sr, 1.0, frequency), sr)
            return output_path, []

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(manager, "OUTPUTS_DIR", tmp),
            patch.object(manager, "TTS_RETRY_COUNT", 1),
            patch.object(stt, "transcribe_full_audio", return_value=transcription),
            patch.object(manager.tts, "generate_speech_with_boundaries_async", side_effect=synthesize),
        ):
            mgr = manager.PipelineManager()
            _, segments, meta = asyncio.run(mgr.process_audio_file(
                "source.wav", target_lang="en", speed_profile="fast",
                preloaded_audio=_tone_burst(sr, 3.0),
            ))
            self.assertEqual(meta["failed_segment_indices"], [0])
            self.assertEqual([s["translated_text"] for s in segments], ["keep", "replace"])
            segments[1].update(translated_text="edited", needs_tts=True)
            session = {"segments": segments, "metadata": meta, "target_lang": "en"}
            asyncio.run(mgr.rebuild_job_audio(meta["job_id"], session))

            # A second rebuild reads both lines from cache, regardless of which
            # parallel task happened to finish first during the edit.
            rebuilt = asyncio.run(mgr.rebuild_job_audio(meta["job_id"], session))
            audio = audio_utils.decode_audio_ffmpeg(rebuilt, sr)
            for start, expected_hz in [(1, 220), (2, 440)]:
                line = audio[start * sr:(start + 1) * sr]
                peak_hz = np.argmax(np.abs(np.fft.rfft(line))) * sr / len(line)
                self.assertAlmostEqual(peak_hz, expected_hz, delta=2.0)

    def test_remix_audio_preserves_full_stereo_song_duration(self):
        sr = 24000
        with tempfile.TemporaryDirectory() as tmp:
            music_path = os.path.join(tmp, "music.wav")
            vocals_path = os.path.join(tmp, "vocals.wav")
            out_path = os.path.join(tmp, "remix.wav")

            music = np.stack([_tone_burst(sr, 3.0, 220.0, 0.2), _tone_burst(sr, 3.0, 330.0, 0.2)], axis=1)
            short_vocals = _tone_burst(sr, 1.2, 180.0, 0.3)
            sf.write(music_path, music, sr)
            sf.write(vocals_path, short_vocals, sr)

            vocal_separator.remix_audio(vocals_path, music_path, out_path, target_duration=3.0)
            mixed, out_sr = sf.read(out_path)
            self.assertEqual(out_sr, sr)
            self.assertEqual(mixed.ndim, 2)
            self.assertEqual(mixed.shape[1], 2)
            self.assertAlmostEqual(len(mixed) / float(sr), 3.0, delta=0.01)

    def test_performance_profile_resolution(self):
        for name, expected_model in (("fast", "tiny"), ("balanced", "base"), ("accurate", "small")):
            cfg = config.resolve_performance_profile(name)
            self.assertEqual(cfg["whisper_model"], expected_model)
            self.assertEqual(cfg["profile_name"], name)


if __name__ == "__main__":
    unittest.main()
