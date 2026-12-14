import unittest
from unittest.mock import patch

from backend import config, translator


class TranslationPipelineTests(unittest.TestCase):
    def test_supported_languages_use_matching_tts_voices(self):
        expected_prefixes = {
            "ta": "ta-IN-",
            "hi": "hi-IN-",
            "te": "te-IN-",
            "ml": "ml-IN-",
            "kn": "kn-IN-",
        }

        for language, prefix in expected_prefixes.items():
            with self.subTest(language=language):
                voice = config.LANGUAGE_VOICE_MAPS[language]["male_adult_neutral"]
                self.assertTrue(voice.startswith(prefix), voice)

    def test_segments_are_translated_and_original_order_is_preserved(self):
        class FakeGoogleTranslator:
            def __init__(self, source, target):
                self.target = target

            def translate(self, text):
                return f"{self.target}:{text}"

        segments = [
            {"text": "first", "start": 0, "end": 1},
            {"text": "[Instrumental]", "start": 1, "end": 2},
            {"text": "last", "start": 2, "end": 3},
        ]

        with patch.object(translator, "GoogleTranslator", FakeGoogleTranslator):
            translated = translator.translate_segments_in_context(segments, "te")

        self.assertEqual(
            [segment["translated_text"] for segment in translated],
            ["te:first", "[Instrumental]", "te:last"],
        )

    def test_translation_failure_does_not_return_source_text_as_success(self):
        with patch.object(translator, "GoogleTranslator", side_effect=ConnectionError("offline")):
            with self.assertRaisesRegex(RuntimeError, "Translation to hi failed"):
                translator.translate_with_retry("hello", "hi", max_retries=1)

    def test_google_rate_limit_uses_the_fallback_provider(self):
        class FakeMyMemoryTranslator:
            def __init__(self, source, target):
                self.source = source
                self.target = target

            def translate(self, text):
                self.text = text
                return "வணக்கம்"

        with patch.object(
            translator,
            "GoogleTranslator",
            side_effect=translator.TooManyRequests(),
        ):
            with patch.object(
                translator,
                "MyMemoryTranslator",
                return_value=FakeMyMemoryTranslator("en-GB", "ta-IN"),
            ) as fallback:
                translated = translator.translate_with_retry(
                    "hello", "ta", source_lang="en"
                )

        self.assertEqual(translated, "வணக்கம்")
        fallback.assert_called_once_with(source="en-GB", target="ta-IN")

    def test_google_rate_limit_message_skips_retries(self):
        class FakeMyMemoryTranslator:
            def __init__(self, source, target):
                pass

            def translate(self, text):
                return "வணக்கம்"

        with patch.object(
            translator,
            "GoogleTranslator",
            side_effect=RuntimeError("Server Error: You made too many requests"),
        ) as google:
            with patch.object(
                translator,
                "MyMemoryTranslator",
                return_value=FakeMyMemoryTranslator("en-GB", "ta-IN"),
            ):
                with patch.object(translator.time, "sleep") as sleep:
                    translated = translator.translate_with_retry(
                        "hello", "ta", max_retries=3, source_lang="en"
                    )

        self.assertEqual(translated, "வணக்கம்")
        google.assert_called_once_with(source="auto", target="ta")
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
