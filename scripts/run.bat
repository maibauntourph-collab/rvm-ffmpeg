@echo off
REM Activate venv if present, then launch the Gradio UI.
cd /d "%~dp0\.."
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python app.py %*
