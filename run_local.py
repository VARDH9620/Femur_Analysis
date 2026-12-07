#!/usr/bin/env python3
"""
Cross-platform local launcher (Windows / Linux / macOS) for the Streamlit workstation.
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    app = root / "bone_web_gui.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", "8501",
    ]
    raise SystemExit(subprocess.call(cmd, cwd=str(root)))


if __name__ == "__main__":
    main()
