@echo off
setlocal

set "APP_DIR=%~dp0dubbing_engine"
set "VENV_PYTHON=%APP_DIR%\.venv\Scripts\python.exe"
set "DEPS_MARKER=%APP_DIR%\.venv\.requirements-installed"

rem Optional profile argument: auto, fast, balanced, or accurate
if not "%~1"=="" (
    if /i "%~1"=="auto" (
        set "DUB_SPEED_PROFILE=auto"
    ) else if /i "%~1"=="fast" (
        set "DUB_SPEED_PROFILE=fast"
    ) else if /i "%~1"=="balanced" (
        set "DUB_SPEED_PROFILE=balanced"
    ) else if /i "%~1"=="accurate" (
        set "DUB_SPEED_PROFILE=accurate"
    ) else (
        echo Unknown profile: %~1
        echo Usage: start.bat [auto^|fast^|balanced^|accurate]
        exit /b 1
    )
) else (
    if not defined DUB_SPEED_PROFILE set "DUB_SPEED_PROFILE=auto"
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo FFmpeg was not found on PATH. Install FFmpeg and try again.
    pause
    exit /b 1
)

where ffprobe >nul 2>nul
if errorlevel 1 (
    echo Warning: ffprobe was not found on PATH; falling back to soundfile for duration checks.
)

if not exist "%VENV_PYTHON%" (
    where py >nul 2>nul
    if errorlevel 1 (
        python -m venv "%APP_DIR%\.venv"
    ) else (
        py -3 -m venv "%APP_DIR%\.venv"
    )
    if errorlevel 1 goto setup_failed
)

if not exist "%DEPS_MARKER%" (
    echo Installing application dependencies...
    "%VENV_PYTHON%" -m pip install --disable-pip-version-check -r "%APP_DIR%\requirements.txt"
    if errorlevel 1 goto setup_failed
    type nul > "%DEPS_MARKER%"
)

rem Windows and low-end CPU runtime settings
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "OMP_WAIT_POLICY=PASSIVE"

echo Starting Audio Translator ^(profile: %DUB_SPEED_PROFILE%^)
if defined WHISPER_MODEL echo Whisper model override: %WHISPER_MODEL%
echo Open http://localhost:8000 in your browser.
echo Tip: For low-end PCs, run: start.bat fast
echo.

cd /d "%APP_DIR%"
"%VENV_PYTHON%" main.py
exit /b %errorlevel%

:setup_failed
echo Setup failed. Check that Python and internet access are available, then run start.bat again.
pause
exit /b 1
