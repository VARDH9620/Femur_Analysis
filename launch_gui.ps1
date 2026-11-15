# Launch Bone AI Studio Web Interface
Set-Location -Path "D:\bone\proximal_femur_analysis_master"
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "  Starting Bone AI Studio Frontend on RTX 3060 GPU" -ForegroundColor Green
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "Opening web interface at http://localhost:8501 ..." -ForegroundColor Yellow
& "D:\bone\venv\Scripts\streamlit.exe" run "D:\bone\bone_web_gui.py" --server.port 8501 --server.headless false
