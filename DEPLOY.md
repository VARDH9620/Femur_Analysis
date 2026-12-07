# Deployment Guide (`Radiology AI Diagnostic Workstation`)

> **Research Notice:** This application is a research visualization prototype only. It does **not** perform osteoporosis diagnosis. Ensure uploaded radiographs are de-identified.

---

## Option 1: Streamlit Community Cloud (CPU, Free Tier)

1. **Push to GitHub** (from the `cleanup` or `main` branch):
   - `.gitignore` automatically excludes `venv/`, `_archive/`, `proximal_femur_analysis_master/`, `femur_analysis/`, `outputs/`, and `.streamlit/secrets.toml`, while keeping `models/best_bone_v2.pt` (`~25 MB`) and `models/best_pelvis_v2.pt` (`~25 MB`) tracked (`!models/*.pt`).
   - Total deployable repo size is **~50.3 MB** (well below GitHub's 100 MB per-file limit).
   - *(Optional)* If your GitHub repo is **public** and you want to keep owner-only NSA/DEXA logic private, uncomment `owner_features.py` in `.gitignore` before pushing.
2. **Create App on Streamlit Community Cloud**:
   - **Repository**: `<your-username>/<your-repo>`
   - **Branch**: `cleanup` (or `main` after merging)
   - **Main file path**: `bone_web_gui.py`
   - **Python version**: `3.13` (also specified in `runtime.txt`)
3. **Configure Secrets (Optional, for Owner-Only Features)**:
   - In Streamlit Cloud **App Settings -> Secrets**, add:
     ```toml
     OWNER_PASSWORD = "your-strong-passphrase"
     ```
   - Locally, put the same key in `.streamlit/secrets.toml` (git-ignored).
4. **Deploy**: Streamlit Cloud installs `requirements.txt`, loads the two checkpoints once via `@st.cache_resource` on CPU, and starts with `sample_images/` ready for immediate demo testing.

---

## Option 2: Docker (Hugging Face Spaces / Render / Any VPS)

1. **Build the CPU container**:
   ```bash
   docker build -t radiology-ai-workstation .
   ```
2. **Run locally or on a VPS**:
   ```bash
   docker run --rm -p 8501:8501 -e OWNER_PASSWORD="your-strong-passphrase" radiology-ai-workstation
   ```
   Open `http://localhost:8501`.
3. **Hugging Face Spaces (Docker SDK)**:
   - Create a Space with **SDK = Docker** (port `8501` or set `app_port: 8501` in Space `README.md` front-matter).
   - Push the repository and set `OWNER_PASSWORD` in **Space Settings -> Variables and secrets**.

---

## Option 3: Local Execution (Windows / Linux / macOS)

- **Windows (1-click)**: Double-click `launch_gui.bat`.
- **Cross-platform Python**:
  ```bash
  python -m venv .venv_cpu
  # Activate venv, then install CPU PyTorch + dependencies:
  pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  python run_local.py
  ```
