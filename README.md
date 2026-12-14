# Audio Translator & Dubbing Engine

A web-based application that translates spoken audio and songs into another language, then generates dubbed audio. It combines speech recognition, machine translation, text-to-speech, and a separate vocal-processing path for songs.

## Features

- Transcribe speech with OpenAI Whisper and translate recognized segments.
- Generate translated speech with Microsoft Edge TTS and selectable voice profiles.
- Process songs by separating vocals from the instrumental track with Demucs, translating the vocal segments, and remixing the generated vocals with the instrumental.
- Review translated segments and edit text or regenerate a segment with a different voice profile.
- Use the included browser interface and FastAPI backend.

## Supported target languages

The backend currently lists English (`en`), Tamil (`ta`), Hindi (`hi`), Telugu (`te`), Malayalam (`ml`), and Kannada (`kn`). Translation and voice availability can vary by language and by the external services used.

## Technology

- Python, FastAPI, and Uvicorn
- OpenAI Whisper for transcription
- `deep-translator` for machine translation
- Edge TTS for speech synthesis
- Demucs for song vocal separation
- librosa, pydub, and related audio-processing libraries

## Run locally

On Windows, run `.\start.bat` from the repository root. It creates the virtual environment and installs requirements on first use, then starts the server.

### Requirements

- Python 3.10 or newer recommended
- FFmpeg available on your `PATH`
- Internet access for model downloads, translation, and Edge TTS

From the repository root:

```bash
cd dubbing_engine
python -m venv .venv
```

Activate the virtual environment, then install and run the app:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python main.py
```

Open <http://localhost:8000> in your browser. The first run may download speech or vocal-separation model files and can take longer than subsequent runs. Processing time and hardware requirements depend on the input length and model configuration.

## API overview

The FastAPI application also provides:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/translate` | Upload an audio file and provide `target_lang` as multipart form data. |
| `GET` | `/lyrics/{job_id}` | Retrieve original and translated segment details for the current server session. |
| `POST` | `/edit-segment/{job_id}` | Update the translated text for a segment. |
| `POST` | `/regenerate-segment/{job_id}` | Generate a segment again using a selected voice profile. |

Interactive API documentation is available at <http://localhost:8000/docs> while the server is running. Generated audio is served from `/outputs/`.

## Project layout

```text
Audio_Translator/
├── dubbing_engine/
│   ├── backend/       # FastAPI routes and audio pipeline
│   ├── index.html     # Web interface
│   ├── script.js      # Browser-side API integration
│   ├── style.css
│   ├── main.py        # Local server entry point
│   └── requirements.txt
├── COMPLETE_PACKAGE_README.md
└── ...
```

## Notes

- Translation and speech synthesis rely on external services and require network access.
- Job details are held in memory for the running server session; restarting the server clears them.
- Only process audio that you have permission to use, and review generated translations before publishing them.
