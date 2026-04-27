@echo off
REM Local installer for the RVM + Chroma Studio MVP (Windows cmd.exe).
REM
REM Usage:  install.bat
REM         install.bat --no-venv      (install into active Python)
REM         install.bat --no-model     (skip RVM weight download)

setlocal EnableDelayedExpansion
cd /d "%~dp0\.."

set USE_VENV=1
set DOWNLOAD_MODEL=1
:parseargs
if "%~1"=="" goto args_done
if /I "%~1"=="--no-venv"  ( set USE_VENV=0 & shift & goto parseargs )
if /I "%~1"=="--no-model" ( set DOWNLOAD_MODEL=0 & shift & goto parseargs )
echo Unknown argument: %~1
exit /b 2
:args_done

echo === RVM + Chroma Studio MVP installer ===
echo.

REM 1. Python --------------------------------------------------------------
where python >nul 2>nul
if errorlevel 1 (
    echo [X] python not on PATH. Install Python 3.10+ from https://www.python.org/
    echo     During install, tick "Add Python to PATH".
    exit /b 1
)
for /f "tokens=*" %%v in ('python -c "import sys; print(\"%%d.%%d\" %% sys.version_info[:2])"') do set PYV=%%v
echo [OK] python %PYV% detected

REM 2. ffmpeg --------------------------------------------------------------
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [!] ffmpeg not on PATH.
    echo     winget install Gyan.FFmpeg
    echo     or:    choco install ffmpeg
    echo     or download: https://ffmpeg.org/download.html
    echo     Continuing — chroma path will fail until ffmpeg is available.
) else (
    echo [OK] ffmpeg detected
)

REM 3. Virtualenv ----------------------------------------------------------
if "%USE_VENV%"=="1" (
    if not exist .venv (
        python -m venv .venv
        echo [OK] created .venv
    )
    call .venv\Scripts\activate.bat
    echo [OK] activated .venv
)

REM 4. pip deps ------------------------------------------------------------
python -m pip install --upgrade pip 1>nul
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [X] pip install failed. See output above.
    exit /b 1
)
echo [OK] installed requirements.txt

REM 5. RVM weights ---------------------------------------------------------
if "%DOWNLOAD_MODEL%"=="1" (
    dir /b models\*.torchscript >nul 2>nul
    if errorlevel 1 (
        python scripts\download_rvm_model.py --variant mobilenetv3 --precision fp32
        echo [OK] RVM mobilenetv3 fp32 downloaded into models\
    ) else (
        echo [OK] RVM checkpoint already present in models\
    )
)

echo.
echo [OK] install complete
echo.
echo Run the UI:
if "%USE_VENV%"=="1" (
    echo   .venv\Scripts\activate.bat
)
echo   python app.py            ^(http://localhost:7860^)
echo.
echo Or:
echo   python scripts\run_chroma_demo.py --help

endlocal
