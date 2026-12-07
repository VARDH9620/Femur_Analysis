@echo off
title Radiology AI Diagnostic Workstation
cd /d "%~dp0"
echo ===================================================
echo   Starting Radiology AI Diagnostic Workstation
echo ===================================================
if exist "%~dp0venv\Scripts\streamlit.exe" (
    "%~dp0venv\Scripts\streamlit.exe" run "%~dp0bone_web_gui.py" --server.port 8501 --server.headless false
) else (
    python -m streamlit run "%~dp0bone_web_gui.py" --server.port 8501 --server.headless false
)
pause
