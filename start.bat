@echo off
setlocal

set "APP_DIR=%~dp0dubbing_engine"
set "VENV_PYTHON=%APP_DIR%\.venv\Scripts\python.exe"
set "DEPS_MARKER=%APP_DIR%\.venv\.requirements-installed"

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo FFmpeg was not found on PATH. Install FFmpeg and try again.
    pause
    exit /b 1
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

cd /d "%APP_DIR%"
"%VENV_PYTHON%" main.py
exit /b %errorlevel%

:setup_failed
echo Setup failed. Check that Python and internet access are available, then run start.bat again.
pause
exit /b 1
