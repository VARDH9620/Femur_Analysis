@echo off
title Bone AI Studio Web Frontend
cd /d "D:\bone\proximal_femur_analysis_master"
echo ===================================================
echo   Starting Bone AI Studio Frontend on RTX 3060 GPU
echo ===================================================
echo Opening web interface in your default browser...
"D:\bone\venv\Scripts\streamlit.exe" run "D:\bone\bone_web_gui.py" --server.port 8501 --server.headless false
pause
