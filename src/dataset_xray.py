#!/usr/bin/env python3
"""
Local X-Ray Dataset Loader & Research Reference Indexer (``dataset/X-ray``).

Loads filenames from ``dataset/X-ray/Xray_Images`` in natural numeric order
and parses ``dataset/X-ray/Xray.xlsx`` using Python's standard library (without
requiring ``openpyxl``). Exposes only non-diagnostic structural reference flags
(implant and fracture indicators) to respect the research-only scope rule.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import DATA_XRAY_EXCEL, DATA_XRAY_IMAGES_DIR


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _natural_sort_key(path: Path) -> tuple:
    """Sort filenames like ``1.png, 2.png, 10.png, 151.png.jpg`` numerically."""
    parts = re.split(r"(\d+)", path.name)
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts)


def list_xray_dataset_images(images_dir: Optional[Path] = None) -> List[Path]:
    """Return all radiograph image paths under ``images_dir`` in natural numeric order."""
    root = Path(images_dir) if images_dir is not None else DATA_XRAY_IMAGES_DIR
    if not root.exists() or not root.is_dir():
        return []
    files = [
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    ]
    return sorted(files, key=_natural_sort_key)


def load_xray_structural_metadata(
    excel_path: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Parse ``Xray.xlsx`` and return per-filename non-diagnostic structural flags
    (``left_implant``, ``right_implant``, ``has_implant``, ``left_fracture``,
    ``right_fracture``, ``has_fracture``).
    """
    xlsx = Path(excel_path) if excel_path is not None else DATA_XRAY_EXCEL
    if not xlsx.exists():
        return {}

    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    records: Dict[str, Dict[str, Any]] = {}
    try:
        with zipfile.ZipFile(xlsx, "r") as zf:
            sst: List[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                sst = [
                    "".join(t.text or "" for t in si.iter(f"{ns}t"))
                    for si in sst_root
                ]
            if "xl/worksheets/sheet1.xml" not in zf.namelist():
                return {}
            ws_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
            rows: List[List[str]] = []
            for row in ws_root.iter(f"{ns}row"):
                vals: List[str] = []
                for cell in row:
                    v_node = cell.find(f"{ns}v")
                    raw_val = v_node.text if v_node is not None and v_node.text is not None else ""
                    if cell.attrib.get("t") == "s" and raw_val != "":
                        idx = int(raw_val)
                        raw_val = sst[idx] if 0 <= idx < len(sst) else ""
                    vals.append(raw_val.strip())
                if vals:
                    rows.append(vals)
    except Exception:
        return {}

    if len(rows) <= 1:
        return {}

    header = [h.strip().lower() for h in rows[0]]
    col_map = {name: i for i, name in enumerate(header)}
    idx_name = col_map.get("x-ray", 0)
    idx_l_bmd = col_map.get("l-bmd", 1)
    idx_r_bmd = col_map.get("r-bmd", 2)

    for row in rows[1:]:
        if idx_name >= len(row):
            continue
        fname = row[idx_name].strip()
        if not fname:
            continue
        l_raw = row[idx_l_bmd].lower() if idx_l_bmd < len(row) else ""
        r_raw = row[idx_r_bmd].lower() if idx_r_bmd < len(row) else ""

        l_imp = "implant" in l_raw
        r_imp = "implant" in r_raw
        l_fx = "fracture" in l_raw
        r_fx = "fracture" in r_raw

        records[fname] = {
            "filename": fname,
            "left_implant": l_imp,
            "right_implant": r_imp,
            "has_implant": l_imp or r_imp,
            "left_fracture": l_fx,
            "right_fracture": r_fx,
            "has_fracture": l_fx or r_fx,
        }
    return records
