#!/usr/bin/env python3
"""
Radiology AI Diagnostic Workstation - Streamlit Research Dashboard
Automated Side-Specific Proximal-Femur Localisation, Segmentation, and ROI Extraction.

Research visualization tool only. Does NOT perform osteoporosis diagnosis.
Radiographs are processed in memory only; nothing is logged or stored on disk.
"""

import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

sys.path.append(str(Path(__file__).resolve().parent))

import importlib
import src.config as _src_config

if not hasattr(_src_config, "DATA_XRAY_EXCEL"):
    for _mod_name in (
        "src.config",
        "src.quality",
        "src.preprocessing",
        "src.localisation",
        "src.roi",
        "src.segmentation",
        "src.dataset_xray",
        "src.pipeline_runner",
    ):
        if _mod_name in sys.modules:
            importlib.reload(sys.modules[_mod_name])

from src.classes import COLOR_PALETTE, NUM_CLASSES
from src.config import (
    BINARY_CKPT,
    DATA_PELVIS_V5,
    DATA_XRAY_EXCEL,
    DATA_XRAY_IMAGES_DIR,
    EVAL_DIR,
    MAX_UPLOAD_MB,
    PELVIS_CKPT,
    RESEARCH_DISCLAIMER,
    SAMPLE_IMAGES_DIR,
)
from src.dataset_xray import list_xray_dataset_images, load_xray_structural_metadata
from evaluate import file_sha256, render_tp_fp_fn_overlay, run_evaluation
from generate_bone_report import generate_pdf_report
from medical_engine import generate_curtain_view, predict_bone_mask_industry
from src.metrics import dice_iou, mean_metrics_excluding_nan, per_class_metrics
from src.pipeline_runner import (
    build_case_csv_rows,
    process_batch_folder,
    run_full_case_analysis,
)

try:
    from src import owner_features
except ImportError:
    owner_features = None

try:
    from monai.networks.nets import UNet
except ImportError:
    UNet = None


ALLOWED_UPLOAD_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}

st.set_page_config(
    page_title="Radiology AI Diagnostic Workstation",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .pacs-header {
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        color: #0284C7;
        letter-spacing: -0.5px;
        margin-bottom: 0.1rem;
    }
    .pacs-subtitle {
        font-size: 0.95rem;
        opacity: 0.85;
        margin-bottom: 0.8rem;
    }
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 8px;
        padding: 12px 16px;
    }
    section[data-testid="stSidebar"] {
        min-width: 330px !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Pre-load MONAI 2D U-Net checkpoints (CPU-safe, uses CUDA when available locally)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bin_model = None
    if BINARY_CKPT.exists() and UNet is not None:
        try:
            ckpt = torch.load(BINARY_CKPT, map_location=device, weights_only=True)
            ch = ckpt.get("channels", (32, 64, 128, 256, 512) if "v2" in BINARY_CKPT.name else (16, 32, 64, 128, 256))
            dropout = 0.15 if "v2" in BINARY_CKPT.name else 0.1
            m = UNet(
                spatial_dims=2, in_channels=1, out_channels=2,
                channels=ch, strides=((2, 2), (2, 2), (2, 2), (2, 2)),
                num_res_units=2, dropout=dropout,
            ).to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            bin_model = m
        except Exception:
            bin_model = None

    pelvis_model = None
    if PELVIS_CKPT.exists() and UNet is not None:
        try:
            ckpt = torch.load(PELVIS_CKPT, map_location=device, weights_only=True)
            ch = ckpt.get("channels", (32, 64, 128, 256, 512) if "v2" in PELVIS_CKPT.name else (16, 32, 64, 128, 256))
            dropout = 0.15 if "v2" in PELVIS_CKPT.name else 0.1
            m = UNet(
                spatial_dims=2, in_channels=1, out_channels=19,
                channels=ch, strides=((2, 2), (2, 2), (2, 2), (2, 2)),
                num_res_units=2, dropout=dropout,
            ).to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            pelvis_model = m
        except Exception:
            pelvis_model = None

    return bin_model, pelvis_model, device


@st.cache_data(show_spinner=False)
def _cached_run_evaluation(
    split: str,
    use_ultra: bool,
    use_tta: bool,
    device_str: str,
    bin_sha: Optional[str],
    pelvis_sha: Optional[str],
) -> Dict[str, Any]:
    """Run held-out evaluation once per (split, settings, checkpoint hashes) combination."""
    _ = (bin_sha, pelvis_sha)  # cache key includes checkpoint SHA-256 hashes
    return run_evaluation(
        data_root=DATA_PELVIS_V5,
        split=split,
        models_mode="both",
        use_ultra=use_ultra,
        use_tta=use_tta,
        out_dir=EVAL_DIR,
        device_arg=device_str,
        seed=42,
    )


def _load_validation_artifacts() -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load pre-computed summary.json, per_class_metrics.csv, and timing.csv if present."""
    sum_path = EVAL_DIR / "summary.json"
    summary_data = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else None
    cls_path = EVAL_DIR / "per_class_metrics.csv"
    df_cls = pd.read_csv(cls_path) if cls_path.exists() else None
    time_path = EVAL_DIR / "timing.csv"
    df_time = pd.read_csv(time_path) if time_path.exists() else None
    return summary_data, df_cls, df_time


def _render_overlays(
    img_gray: np.ndarray,
    multi_mask: np.ndarray,
    bone_mask: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build original BGR, 18-class overlay, solid green overlay, and 3-panel triptych."""
    h, w = img_gray.shape[:2]
    orig_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    contours_img = np.zeros((h, w), dtype=np.uint8)
    for c in range(1, 19):
        if c != 13:
            c_cnts, _ = cv2.findContours((multi_mask == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(contours_img, c_cnts, -1, 255, 1)

    green_overlay = orig_bgr.copy()
    green = np.zeros_like(orig_bgr)
    green[:, :] = [0, 255, 0]
    if np.any(bone_mask > 0):
        green_overlay[bone_mask > 0] = cv2.addWeighted(
            orig_bgr[bone_mask > 0], 1.0 - alpha, green[bone_mask > 0], alpha, 0
        )
    green_overlay[contours_img > 0] = [255, 255, 255]

    multi_overlay = orig_bgr.copy()
    color_layer = np.zeros_like(orig_bgr)
    for c in range(1, 19):
        if c != 13:
            idx = multi_mask == c
            if np.any(idx):
                color_layer[idx] = COLOR_PALETTE.get(c, (0, 255, 0))
    has_multi = (multi_mask > 0) & (multi_mask != 13)
    if np.any(has_multi):
        multi_overlay[has_multi] = cv2.addWeighted(
            orig_bgr[has_multi], 1.0 - alpha, color_layer[has_multi], alpha, 0
        )
    multi_overlay[contours_img > 0] = [255, 255, 255]

    mask_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    mask_bgr[bone_mask > 0] = [255, 255, 255]
    mask_bgr[contours_img > 0] = [0, 0, 0]
    triptych_bgr = np.hstack([orig_bgr, mask_bgr, green_overlay])
    return orig_bgr, multi_overlay, green_overlay, triptych_bgr


def _draw_localisation_boxes(orig_bgr: np.ndarray, loc: Dict[str, Any]) -> np.ndarray:
    """Annotate Patient Right and Left bounding boxes and centroids on BGR radiograph."""
    vis = orig_bgr.copy()
    colors_map = {"Right": (0, 191, 255), "Left": (255, 144, 30)}
    for side in ("Right", "Left"):
        s_det = loc.get(side, {})
        if not s_det.get("present"):
            continue
        x0, y0, x1, y1 = s_det["bbox"]
        cx, cy = [int(round(v)) for v in s_det["centroid"]]
        col = colors_map[side]
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
        cv2.circle(vis, (cx, cy), 5, (0, 255, 255), -1)
        lbl = f"{side} ({s_det['confidence']:.2f})"
        cv2.putText(vis, lbl, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    return vis


def _draw_artefact_overlay(enhanced_u8: np.ndarray, artefact_report: Dict[str, Any]) -> np.ndarray:
    """Highlight detected border marker masks (amber) and suspected implant mask (red)."""
    vis = cv2.cvtColor(enhanced_u8, cv2.COLOR_GRAY2BGR)
    m_mask = artefact_report.get("marker_mask_resized")
    if m_mask is not None and m_mask.shape == enhanced_u8.shape and np.any(m_mask > 0):
        vis[m_mask > 0] = (0, 215, 255)
    i_mask = artefact_report.get("implant_mask_resized")
    if i_mask is not None and i_mask.shape == enhanced_u8.shape and np.any(i_mask > 0):
        vis[i_mask > 0] = (0, 0, 255)
    return vis


bin_model, pelvis_model, device = load_models()
is_cpu = device.type == "cpu"
if "reviewer_decisions" not in st.session_state:
    st.session_state["reviewer_decisions"] = {}

owner_unlocked = bool(
    owner_features is not None and owner_features.is_owner_unlocked(st.session_state)
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### 🩻 Diagnostic Suite")
    st.caption(f"Compute: `{device.type.upper()}` | In-Memory Privacy Mode")
    st.divider()

    mode_options = ["Single Radiograph Analysis"]
    if DATA_PELVIS_V5.exists() or DATA_XRAY_IMAGES_DIR.exists():
        mode_options.append("Batch Folder Processing")
    app_mode = st.radio("Workflow Mode:", mode_options, index=0)

    st.markdown("#### 1. Preprocessing (Objective 1)")
    clahe_clip = st.slider("CLAHE Clip Limit", min_value=1.0, max_value=4.0, value=2.0, step=0.25)
    use_bilateral = st.checkbox("Edge-Preserving Bilateral Denoise", value=True)
    auto_exclude_implants = st.checkbox(
        "Auto-Eliminate Implanted Femur",
        value=True,
        help="Automatically excludes any femur side containing a metallic prosthesis from segmentation, ROI extraction, and morphometry.",
    )

    st.markdown("#### 2. Segmentation & Tuning")
    confidence_th = st.slider("Cortical Sensitivity", min_value=0.20, max_value=0.80, value=0.45, step=0.05)
    enable_ultra = st.checkbox(
        "Full Dual-Engine Ultra Precision",
        value=True,
        help="Fuses binary cortical bone anchor with 19-class segmentation for sharper margins.",
    )
    enable_tta = st.checkbox(
        "Test-Time Augmentation (Flip TTA)",
        value=True,
        help="Horizontal flip ensembling for sharper, bilaterally consistent predictions.",
    )

    st.markdown("#### 3. Calibration & Symmetry")
    calib_preset = st.selectbox(
        "Detector Calibration Preset:",
        [
            "Standard Digital X-Ray (0.175 mm/px)",
            "High-Resolution Detector (0.140 mm/px)",
            "Computed Radiography (CR 0.200 mm/px)",
            "Anatomical Auto-Scale (Femoral Head Ø 46mm)",
            "Custom Pixel Spacing",
        ],
        index=0,
    )
    if calib_preset == "Custom Pixel Spacing":
        pixel_spacing: Any = st.slider("Pixel Pitch (mm/px)", min_value=0.08, max_value=0.35, value=0.175, step=0.005)
    elif "0.140" in calib_preset:
        pixel_spacing = 0.140
    elif "0.200" in calib_preset:
        pixel_spacing = 0.200
    elif "Anatomical" in calib_preset:
        pixel_spacing = "auto"
    else:
        pixel_spacing = 0.175

    sym_col1, sym_col2 = st.columns(2)
    sym_tol_lo = sym_col1.number_input("Symmetry Min", min_value=0.50, max_value=1.00, value=0.85, step=0.05)
    sym_tol_hi = sym_col2.number_input("Symmetry Max", min_value=1.00, max_value=1.50, value=1.15, step=0.05)

    st.divider()
    timing_sidebar_slot = st.empty()

    # Held-out test split benchmark (local run via evaluate.py OR pre-computed summary.json on web)
    test_dir = DATA_PELVIS_V5 / "test"
    st.divider()
    with st.expander("📊 Held-Out Test Benchmark (Dice & IoU)", expanded=False):
        if test_dir.exists():
            eval_split = st.selectbox("Split", ["test", "valid"], index=0)
            if st.button("Run evaluation", use_container_width=True):
                prog_bar = st.progress(0.0, text="Starting evaluation...")

                def _on_prog(idx: int, total: int, cname: str) -> None:
                    frac = float(idx) / max(1, total)
                    prog_bar.progress(min(1.0, frac), text=f"Evaluating {cname} ({idx}/{total})")

                bin_sha = file_sha256(BINARY_CKPT)
                pelvis_sha = file_sha256(PELVIS_CKPT)
                # Use live progress callback on fresh run, or cached summary if settings unchanged
                if st.session_state.get("last_eval_key") == (eval_split, enable_ultra, enable_tta, device.type, bin_sha, pelvis_sha):
                    summary_res = _cached_run_evaluation(eval_split, enable_ultra, enable_tta, device.type, bin_sha, pelvis_sha)
                else:
                    summary_res = run_evaluation(
                        data_root=DATA_PELVIS_V5,
                        split=eval_split,
                        models_mode="both",
                        use_ultra=enable_ultra,
                        use_tta=enable_tta,
                        out_dir=EVAL_DIR,
                        device_arg=device.type,
                        seed=42,
                        progress_callback=_on_prog,
                    )
                    st.session_state["last_eval_key"] = (eval_split, enable_ultra, enable_tta, device.type, bin_sha, pelvis_sha)
                prog_bar.progress(1.0, text="Evaluation complete.")
                st.session_state["latest_eval_summary"] = summary_res
        else:
            st.info("Dataset not available in this deployment. Showing pre-computed held-out test results.")

        val_summary, _, _ = _load_validation_artifacts()
        if val_summary and val_summary.get("aggregates"):
            aggs = val_summary["aggregates"]
            b_u = aggs.get("unet_binary_dice") or {}
            b_i = aggs.get("unet_binary_iou") or {}
            m_u = aggs.get("multi_mean_dice") or {}
            if b_u.get("mean") is not None:
                st.metric("Binary U-Net Dice / IoU", f"{b_u['mean']:.4f} ± {b_u.get('std', 0):.4f} / {b_i.get('mean', 0):.4f}")
            if m_u.get("mean") is not None:
                st.metric("19-Class Mean Dice", f"{m_u['mean']:.4f} ± {m_u.get('std', 0):.4f}")

    # Neutral collapsed expander for owner-only features
    if owner_features is not None:
        st.divider()
        with st.expander("Session", expanded=False):
            if owner_unlocked:
                st.caption("Extended session active.")
                if st.button("Lock Session", use_container_width=True):
                    owner_features.lock_owner_session(st.session_state)
                    st.rerun()
            else:
                with st.form("owner_unlock_form", clear_on_submit=True):
                    pw_input = st.text_input(
                        "Key",
                        type="password",
                        label_visibility="collapsed",
                        placeholder="Session key",
                    )
                    unlock_btn = st.form_submit_button("Verify", use_container_width=True)
                if unlock_btn:
                    secrets_map = None
                    try:
                        secrets_map = st.secrets
                    except Exception:
                        secrets_map = None
                    ok, msg = owner_features.verify_owner_password(
                        pw_input, st.session_state, secrets_mapping=secrets_map
                    )
                    if ok:
                        st.rerun()
                    else:
                        st.warning(msg)


# ---------------- HEADER & RESEARCH/PRIVACY DISCLAIMER ----------------
st.markdown('<div class="pacs-header">🩻 Radiology AI Diagnostic Workstation</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="pacs-subtitle">Automated Side-Specific Proximal-Femur Localisation, Segmentation, and ROI Extraction</div>',
    unsafe_allow_html=True,
)
st.info(f"**{RESEARCH_DISCLAIMER}**")

# ---------------- BATCH FOLDER MODE (LOCAL ONLY) ----------------
if app_mode == "Batch Folder Processing":
    st.subheader("📁 Batch Folder Processing")
    default_folder = (
        str(DATA_XRAY_IMAGES_DIR)
        if DATA_XRAY_IMAGES_DIR.exists()
        else (str(DATA_PELVIS_V5 / "test") if (DATA_PELVIS_V5 / "test").exists() else str(SAMPLE_IMAGES_DIR))
    )
    folder_input = st.text_input("Folder path containing AP radiographs (PNG/JPG/BMP/DCM):", value=default_folder)
    max_batch = st.number_input("Max images to process (0 = all)", min_value=0, value=5, step=1)

    if st.button("▶️ Run Batch Analysis", use_container_width=True):
        folder_p = Path(folder_input)
        if not folder_p.exists() or not folder_p.is_dir():
            st.error(f"Directory not found: {folder_input}")
        else:
            with st.spinner("Processing batch folder..."):
                df_batch = process_batch_folder(
                    folder_path=folder_p,
                    bin_model=bin_model,
                    pelvis_model=pelvis_model,
                    device=device,
                    pixel_spacing_mm=pixel_spacing,
                    confidence_th=confidence_th,
                    enable_ultra=enable_ultra,
                    use_tta=enable_tta,
                    symmetry_tolerance=(sym_tol_lo, sym_tol_hi),
                    reviewer_map=st.session_state["reviewer_decisions"],
                    save_roi_dir=None,
                    max_files=None if max_batch == 0 else int(max_batch),
                    include_owner_features=owner_unlocked,
                )
            st.success(f"Processed {df_batch['case_id'].nunique() if not df_batch.empty else 0} images ({len(df_batch)} side rows).")
            st.dataframe(df_batch, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 Download Combined Batch CSV",
                data=df_batch.to_csv(index=False).encode("utf-8"),
                file_name="batch_proximal_femur_measurements.csv",
                mime="text/csv",
                use_container_width=True,
            )
    st.stop()


# ---------------- SINGLE RADIOGRAPH INPUT ----------------
input_choices = ["📂 Upload Custom Radiograph", "📋 Sample Radiographs (Demo)"]
xray_files = list_xray_dataset_images() if DATA_XRAY_IMAGES_DIR.exists() else []
if xray_files:
    input_choices.append("🩻 Local X-ray Dataset")
if (DATA_PELVIS_V5 / "test").exists() or (DATA_PELVIS_V5 / "valid").exists():
    input_choices.append("🧪 Local Dataset Case (v5i)")

source_mode = st.radio("Select Radiograph Input:", input_choices, horizontal=True)

img_input: Any = None
case_id = "Custom_Case"
gt_image_path: Optional[Path] = None
xray_ref_meta: Optional[Dict[str, Any]] = None

if source_mode == "📂 Upload Custom Radiograph":
    uploaded = st.file_uploader(
        f"Drop de-identified AP Hip/Pelvic Radiograph here (PNG, JPG, BMP, TIF, DICOM .dcm; max {MAX_UPLOAD_MB} MB)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"],
    )
    if uploaded is not None:
        ext = Path(uploaded.name).suffix.lower()
        raw_bytes = uploaded.getvalue()
        size_mb = len(raw_bytes) / (1024.0 * 1024.0)
        if ext not in ALLOWED_UPLOAD_EXTS:
            st.error(f"Unsupported file format: {ext}")
            st.stop()
        if size_mb > MAX_UPLOAD_MB:
            st.error(f"File exceeds {MAX_UPLOAD_MB} MB limit ({size_mb:.1f} MB).")
            st.stop()

        case_id = Path(uploaded.name).stem
        if ext == ".dcm":
            # Process DICOM in memory via temporary handle that is immediately removed
            with tempfile.NamedTemporaryFile(suffix=".dcm", delete=True) as tmp_dcm:
                tmp_dcm.write(raw_bytes)
                tmp_dcm.flush()
                from src.preprocessing import load_radiograph_input
                arr_dcm, meta_dcm = load_radiograph_input(Path(tmp_dcm.name))
                img_input = arr_dcm
                if meta_dcm.get("photometric_interpretation") == "MONOCHROME1":
                    from src.preprocessing import convert_to_grayscale
                    img_input = convert_to_grayscale(arr_dcm, is_monochrome1=True)
        else:
            # cv2.imdecode strips all EXIF/file metadata and decodes raw pixels in memory
            file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
            decoded = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
            if decoded is None:
                st.error("Unable to decode uploaded radiograph image.")
                st.stop()
            img_input = decoded
elif source_mode == "📋 Sample Radiographs (Demo)":
    if SAMPLE_IMAGES_DIR.exists():
        sample_files = sorted(
            p for p in SAMPLE_IMAGES_DIR.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if sample_files:
            sel_sample = st.selectbox("Choose an anonymised sample radiograph:", [f.name for f in sample_files], index=0)
            sel_path = SAMPLE_IMAGES_DIR / sel_sample
            img_input = cv2.imread(str(sel_path), cv2.IMREAD_UNCHANGED)
            case_id = sel_path.stem
elif source_mode == "🩻 Local X-ray Dataset" and xray_files:
    sel_xray = st.selectbox(
        f"Choose an AP radiograph from local dataset ({len(xray_files)} images):",
        [f.name for f in xray_files],
        index=0,
    )
    sel_path = DATA_XRAY_IMAGES_DIR / sel_xray
    img_input = cv2.imread(str(sel_path), cv2.IMREAD_UNCHANGED)
    case_id = sel_path.stem
    meta_map = load_xray_structural_metadata(DATA_XRAY_EXCEL)
    xray_ref_meta = meta_map.get(sel_xray)
    if xray_ref_meta:
        flags = []
        if xray_ref_meta["right_implant"]:
            flags.append("Right Implant (ref)")
        if xray_ref_meta["left_implant"]:
            flags.append("Left Implant (ref)")
        if xray_ref_meta["right_fracture"]:
            flags.append("Right Fracture (ref)")
        if xray_ref_meta["left_fracture"]:
            flags.append("Left Fracture (ref)")
        if flags:
            st.caption(f"Dataset structural reference flags (non-diagnostic): `{', '.join(flags)}`")
else:
    benchmarks_dir = DATA_PELVIS_V5 / "test"
    if not benchmarks_dir.exists():
        benchmarks_dir = DATA_PELVIS_V5 / "valid"
    if benchmarks_dir.exists():
        cand_files = sorted(
            f for f in benchmarks_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".png", ".bmp"} and "_gt" not in f.name and "_mask" not in f.name
        )
        if cand_files:
            sel_case = st.selectbox("Choose a local v5i radiograph:", [f.name for f in cand_files], index=0)
            sel_path = benchmarks_dir / sel_case
            img_input = cv2.imread(str(sel_path), cv2.IMREAD_UNCHANGED)
            case_id = sel_path.stem
            gt_image_path = sel_path

if img_input is None:
    st.info("👆 Upload a de-identified AP radiograph or pick a sample radiograph to begin.")
    st.stop()

# ---------------- EXECUTE PIPELINE IN MEMORY ----------------
with st.spinner("Running Objective 1–3 pipeline in memory (Preprocessing → Segmentation → Localisation → ROIs & QA)..."):
    analysis = run_full_case_analysis(
        img_source=img_input,
        case_id=case_id,
        bin_model=bin_model,
        pelvis_model=pelvis_model,
        device=device,
        confidence_th=confidence_th,
        enable_ultra=enable_ultra,
        use_tta=enable_tta,
        pixel_spacing_mm=pixel_spacing,
        clahe_clip_limit=clahe_clip,
        use_bilateral=use_bilateral,
        symmetry_tolerance=(sym_tol_lo, sym_tol_hi),
        save_roi_dir=None,
        auto_exclude_implants=auto_exclude_implants,
    )

with timing_sidebar_slot.container():
    st.markdown("#### ⏱️ Processing Time per Stage")
    t_ms = analysis["stage_timings_ms"]
    st.dataframe(
        pd.DataFrame([
            {"Stage": "1. Preprocessing", "Time (ms)": t_ms["preprocessing_ms"]},
            {"Stage": "2. U-Net Segmentation", "Time (ms)": t_ms["segmentation_ms"]},
            {"Stage": "3. Femur Localisation", "Time (ms)": t_ms["localisation_ms"]},
            {"Stage": "4. ROIs & Measurements", "Time (ms)": t_ms["roi_measurements_ms"]},
            {"Stage": "5. AI QA Supervisor", "Time (ms)": t_ms["qa_supervisor_ms"]},
            {"Stage": "Total Pipeline", "Time (ms)": t_ms["total_ms"]},
        ]),
        use_container_width=True,
        hide_index=True,
    )

img_gray = analysis["img_gray"]
prep = analysis["preprocess"]
artefact_rep = prep["artefact_report"]
seg = analysis["segmentation"]
multi_mask = seg["multi_mask"]
bone_mask = seg["bone_mask"]
side_masks = analysis["side_masks"]
loc = analysis["localisation"]
rois = analysis["rois"]
qa_results = analysis["qa"]
stats = analysis["stats"]

# ==============================================================================
# DISPLAY ORDER 1 TO 10 (STRICTLY PER OBJECTIVE 4)
# ==============================================================================

# 1. Original AP hip radiograph
st.divider()
st.subheader("1. Original AP Hip Radiograph")
orig_disp_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
st.image(
    cv2.cvtColor(orig_disp_bgr, cv2.COLOR_BGR2RGB),
    caption=f"Case: {case_id} ({img_gray.shape[1]} × {img_gray.shape[0]} px) | Total time: {t_ms['total_ms']:.0f} ms",
    use_container_width=True,
)

# 2. Preprocessed image (with optional artefact masks)
st.divider()
st.subheader("2. Preprocessed Image & Artefact Masking")
show_artefact_masks = st.checkbox("Show detected artefact masks (border markers = amber, suspected implant = red)", value=False)
if show_artefact_masks:
    prep_vis = _draw_artefact_overlay(prep["enhanced"], artefact_rep)
    st.image(cv2.cvtColor(prep_vis, cv2.COLOR_BGR2RGB), caption="Enhanced Image + Detected Artefact Masks", use_container_width=True)
else:
    st.image(
        prep["enhanced"],
        caption=(
            f"Standardized & CLAHE-Enhanced (clipLimit={clahe_clip:.2f}, bilateral={use_bilateral}"
            + (", color overlays stripped" if artefact_rep.get("color_annotations_stripped") else "")
            + ")"
        ),
        clamp=True,
        use_container_width=True,
    )

# 3. Left and right femur masks
st.divider()
st.subheader("3. Left and Right Proximal Femur Masks & Localisation")
m_col1, m_col2, m_col3 = st.columns(3)
with m_col1:
    st.markdown("**Patient Right Mask (Image Left)**")
    st.image(side_masks["Right"], caption=f"Method: {loc['Right']['method']} | Conf: {loc['Right']['confidence']:.2f}", clamp=True, use_container_width=True)
with m_col2:
    st.markdown("**Patient Left Mask (Image Right)**")
    st.image(side_masks["Left"], caption=f"Method: {loc['Left']['method']} | Conf: {loc['Left']['confidence']:.2f}", clamp=True, use_container_width=True)
with m_col3:
    st.markdown("**Bilateral Localisation Boxes**")
    loc_vis = _draw_localisation_boxes(orig_disp_bgr, loc)
    st.image(cv2.cvtColor(loc_vis, cv2.COLOR_BGR2RGB), caption=f"Cross-check: {loc['independent_method']}", use_container_width=True)

# 4. Segmentation overlay (alpha slider)
st.divider()
st.subheader("4. Segmentation Overlay")
ov_c1, ov_c2 = st.columns([2, 1])
with ov_c1:
    alpha_val = st.slider("Overlay Alpha", min_value=0.0, max_value=1.0, value=0.45, step=0.05)
with ov_c2:
    vis_mode = st.selectbox(
        "Overlay Display Mode:",
        ["18-Class Anatomical Overlay", "Solid Bone Mask Overlay", "Interactive Split Curtain", "PACS 3-Panel Triptych"],
        index=0,
    )

orig_bgr, multi_overlay, green_overlay, triptych_bgr = _render_overlays(img_gray, multi_mask, bone_mask, alpha=alpha_val)
if vis_mode == "Interactive Split Curtain":
    split_pos = st.slider("Curtain Position", 0.0, 1.0, 0.50, 0.02)
    curtain = generate_curtain_view(img_gray, green_overlay, split_ratio=split_pos)
    st.image(cv2.cvtColor(curtain, cv2.COLOR_BGR2RGB), use_container_width=True)
elif vis_mode == "PACS 3-Panel Triptych":
    st.image(cv2.cvtColor(triptych_bgr, cv2.COLOR_BGR2RGB), caption="[Original | Binary Bone Mask | Edge-Snapped Overlay]", use_container_width=True)
elif vis_mode == "Solid Bone Mask Overlay":
    st.image(cv2.cvtColor(green_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
else:
    st.image(cv2.cvtColor(multi_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)

# 5. Separate left and right proximal-femur crops with Head / Neck / Trochanter ROI tabs
st.divider()
st.subheader("5. Side-Specific Proximal Femur Crops & Anatomical ROIs")
roi_cols = st.columns(2)
for col, side, label in zip(
    roi_cols,
    ("Right", "Left"),
    ("Patient Right Femur (Image Left)", "Patient Left Femur (Image Right)"),
):
    with col:
        st.markdown(f"#### 🦴 {label}")
        s_roi = rois.get(side, {})
        if not s_roi.get("present"):
            if s_roi.get("excluded_reason") == "metallic_implant":
                st.warning(f"{side} proximal femur automatically eliminated (metallic implant detected).")
            else:
                st.info(f"{side} proximal femur not detected in field of view.")
            continue

        t_comb, t_head, t_neck, t_troch = st.tabs(["Combined Crop", "Femoral Head", "Femoral Neck", "Trochanteric Region"])
        with t_comb:
            st.image(cv2.cvtColor(s_roi["overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Original frame bbox (x0,y0,x1,y1): `{s_roi['bbox_xyxy']}`")
            _, comb_png = cv2.imencode(".png", s_roi["crop_bgr"])
            st.download_button(f"📥 Download {side} Combined (PNG)", comb_png.tobytes(), f"{case_id}_{side.lower()}_combined.png", "image/png", use_container_width=True)
        with t_head:
            h_roi = s_roi["head_roi"]
            st.image(cv2.cvtColor(h_roi["overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Head bbox: `{h_roi['bbox_xyxy']}` | Fitted Circle Ø: `{h_roi['fitted_circle']['diameter_mm']:.1f} mm`")
        with t_neck:
            n_roi = s_roi["neck_roi"]
            st.image(cv2.cvtColor(n_roi["overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Neck bbox: `{n_roi['bbox_xyxy']}` | Min Width: `{n_roi['min_neck_width_mm']:.1f} mm ({n_roi['min_neck_width_px']:.1f} px)`")
        with t_troch:
            tr_roi = s_roi["trochanter_roi"]
            st.image(cv2.cvtColor(tr_roi["overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(f"Trochanter bbox: `{tr_roi['bbox_xyxy']}` | Source: `{tr_roi['method']}`")

        # Owner-only features (completely absent when locked)
        if owner_unlocked and owner_features is not None:
            own_m = owner_features.extract_owner_metrics(s_roi)
            with st.expander(f"🔐 Owner Diagnostics (Research-Only): {side} NSA / CCD & DEXA Box", expanded=True):
                st.image(cv2.cvtColor(s_roi["morphometry_overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
                st.metric("Neck-Shaft Angle (NSA / Research-Only)", f"{own_m.get('nsa_deg', 0):.1f}°", own_m.get("nsa_status", ""))
                st.caption(
                    f"DEXA Neck ROI Box: {own_m.get('dexa_box_w_mm', 0):.1f} × {own_m.get('dexa_box_h_mm', 0):.1f} mm | "
                    f"Cortical Ratio: {own_m.get('cortical_ratio', 0.0):.2f}"
                )

# 6. Basic measurements table (px and mm, per side, plus symmetry)
st.divider()
st.subheader("6. Basic Measurements & Bilateral Symmetry")
meas_rows = []
for side in ("Right", "Left"):
    s_roi = rois.get(side, {})
    if s_roi.get("present"):
        meas_rows.append({
            "Side": f"Patient {side}",
            "Scale (mm/px)": f"{s_roi['pixel_spacing_mm']:.4f}",
            "Head Diameter": f"{s_roi['head_diameter_mm']:.1f} mm ({s_roi['head_diameter_px']:.1f} px)",
            "Min Neck Width": f"{s_roi['neck_width_mm']:.1f} mm ({s_roi['neck_width_px']:.1f} px)",
            "Femoral Area": f"{s_roi['femoral_area_cm2']:.2f} cm² ({s_roi['femoral_area_px']:,} px)",
            "Femoral Perimeter": f"{s_roi['femoral_perimeter_mm']:.1f} mm ({s_roi['femoral_perimeter_px']:.1f} px)",
        })
    else:
        excl_imp = s_roi.get("excluded_reason") == "metallic_implant"
        meas_rows.append({
            "Side": f"Patient {side}",
            "Scale (mm/px)": "-",
            "Head Diameter": "Excluded (Metallic Implant)" if excl_imp else "Not detected",
            "Min Neck Width": "-",
            "Femoral Area": "-",
            "Femoral Perimeter": "-",
        })
st.dataframe(pd.DataFrame(meas_rows), use_container_width=True, hide_index=True)

sym = rois["symmetry"]
sym_df = pd.DataFrame([
    {"Metric": "Femoral Area", "Left": sym["area"]["left"], "Right": sym["area"]["right"], "L/R Ratio": sym["area"]["ratio"], "Status": sym["area"]["status"]},
    {"Metric": "Head Diameter (px)", "Left": sym["head_diameter"]["left"], "Right": sym["head_diameter"]["right"], "L/R Ratio": sym["head_diameter"]["ratio"], "Status": sym["head_diameter"]["status"]},
    {"Metric": "Min Neck Width (px)", "Left": sym["neck_width"]["left"], "Right": sym["neck_width"]["right"], "L/R Ratio": sym["neck_width"]["ratio"], "Status": sym["neck_width"]["status"]},
    {"Metric": "Femoral Perimeter (px)", "Left": sym["perimeter"]["left"], "Right": sym["perimeter"]["right"], "L/R Ratio": sym["perimeter"]["ratio"], "Status": sym["perimeter"]["status"]},
])
st.caption(f"Bilateral Symmetry Tolerance: `{sym['tolerance'][0]:.2f} – {sym['tolerance'][1]:.2f}`")
st.dataframe(sym_df, use_container_width=True, hide_index=True)

# 7. Segmentation confidence per side (metric card + progress bar)
st.divider()
st.subheader("7. Segmentation Confidence per Side")
c_col1, c_col2 = st.columns(2)
for col, side in zip((c_col1, c_col2), ("Right", "Left")):
    c_info = seg["confidence"][side]
    with col:
        st.metric(
            label=f"Patient {side} Segmentation Confidence",
            value=f"{c_info['confidence'] * 100:.1f}%",
            delta=f"Mean prob: {c_info['mean_prob']:.3f} | <0.6 frac: {c_info['low_conf_fraction']*100:.1f}%",
        )
        st.progress(float(np.clip(c_info["confidence"], 0.0, 1.0)))

# 8. Image-quality warnings and the implant warning
st.divider()
st.subheader("8. Image Quality & Implant Warnings")
q_info = artefact_rep["quality"]
if artefact_rep["implant_suspected"]:
    imp_sides = artefact_rep.get("implanted_sides") or []
    imp_action = (
        f" Auto-eliminated implanted femur side(s): **{', '.join(imp_sides)}** from segmentation, ROIs, and morphometry."
        if imp_sides
        else " Morphometry and bone measurements may be affected."
    )
    st.warning(
        f"⚠️ **Suspected Metallic Implant Detected:** {artefact_rep['implant_area_pct']:.2f}% of bone area "
        f"exceeds 99.8th percentile saturated intensity.{imp_action}"
    )
for w_msg in q_info["warnings"]:
    st.warning(f"⚠️ **Image Quality Warning:** {w_msg}")
for w_msg in loc["warnings"]:
    st.warning(f"⚠️ **Localisation Warning:** {w_msg}")
for w_msg in rois["warnings"]:
    st.warning(f"⚠️ **ROI Warning:** {w_msg}")

if not analysis["warnings"]:
    st.success(
        f"✅ **All Quality & Implant Checks Passed** — Sharpness={q_info['sharpness_laplacian_var']:.1f}, "
        f"Contrast={q_info['contrast_std']:.1f}, Overexposure={q_info['overexposure_pct']:.2f}%."
    )

# 9. Quality review block: 5-check AI QA verdict + in-memory reviewer decision per image
st.divider()
st.subheader("9. Quality Review & Human Decision")
if qa_results["status"] == "VERIFIED":
    st.success(f"**{qa_results['verdict_title']}** — {qa_results['summary']}")
else:
    st.warning(f"**{qa_results['verdict_title']}** — {qa_results['summary']}")

with st.expander(f"🔎 5-Check AI QA Checklist ({qa_results['passed_count']}/{qa_results['total_checks']} Passed)", expanded=False):
    st.dataframe(pd.DataFrame(qa_results["checklist"]), use_container_width=True, hide_index=True)

existing_rev = st.session_state["reviewer_decisions"].get(case_id, {})
decision_options = ["Accept", "Reject", "Needs review"]
default_idx = decision_options.index(existing_rev["decision"]) if existing_rev.get("decision") in decision_options else 2

with st.form(key=f"review_form_{case_id}"):
    r_c1, r_c2 = st.columns([1, 2])
    with r_c1:
        rev_decision = st.selectbox("Reviewer Decision", decision_options, index=default_idx)
        rev_code = st.text_input("Reviewer ID / Initials (no patient PHI)", value=existing_rev.get("reviewer", ""))
    with r_c2:
        rev_comment = st.text_area("Reviewer Comment", value=existing_rev.get("comment", ""))
    submitted_rev = st.form_submit_button("💾 Save Reviewer Decision (Session)")

if submitted_rev:
    st.session_state["reviewer_decisions"][case_id] = {
        "decision": rev_decision,
        "reviewer": rev_code.strip(),
        "comment": rev_comment.strip(),
    }
    st.success(f"Stored decision '{rev_decision}' for {case_id} in current session.")

active_rev = st.session_state["reviewer_decisions"].get(
    case_id, {"decision": rev_decision, "reviewer": rev_code, "comment": rev_comment}
)

# Optional single-image ground-truth evaluation (ONLY for local benchmark cases with GT masks)
single_case_gt_metrics: Optional[Dict[str, Any]] = None
if gt_image_path is not None:
    gt_bin_p = gt_image_path.with_name(f"{gt_image_path.stem}_gtmask.png")
    gt_19_p = gt_image_path.with_name(f"{gt_image_path.stem}_gtmask19.png")
    gt_bin_arr = cv2.imread(str(gt_bin_p), cv2.IMREAD_GRAYSCALE) if gt_bin_p.exists() else None
    gt_19_arr = cv2.imread(str(gt_19_p), cv2.IMREAD_GRAYSCALE) if gt_19_p.exists() else None
    if gt_bin_arr is not None or gt_19_arr is not None:
        st.divider()
        st.subheader("🧪 Single-Image Ground-Truth Evaluation (Benchmark Case Only)")
        single_case_gt_metrics = {}
        gt_cols = st.columns(3)
        tp_fp_fn_pred = None
        tp_fp_fn_gt = None

        if gt_bin_arr is not None and bin_model is not None:
            bin_direct, _ = predict_bone_mask_industry(bin_model, img_gray, device, img_size=512, confidence=0.5, use_tta=enable_tta)
            bd, bi = dice_iou(bin_direct, gt_bin_arr)
            single_case_gt_metrics["binary_dice"] = round(bd, 4)
            single_case_gt_metrics["binary_iou"] = round(bi, 4)
            gt_cols[0].metric("Binary U-Net Dice / IoU", f"{bd:.4f} / {bi:.4f}")
            tp_fp_fn_pred, tp_fp_fn_gt = bin_direct, gt_bin_arr

        if gt_19_arr is not None:
            pred_solid = ((multi_mask > 0) & (multi_mask != 13)).astype(np.uint8) * 255
            gt_solid = ((gt_19_arr > 0) & (gt_19_arr != 13)).astype(np.uint8) * 255
            sd, si = dice_iou(pred_solid, gt_solid)
            pc_df = per_class_metrics(multi_mask, gt_19_arr, num_classes=NUM_CLASSES)
            md, _ = mean_metrics_excluding_nan(pc_df)
            single_case_gt_metrics["solid_bone_dice"] = round(sd, 4)
            single_case_gt_metrics["solid_bone_iou"] = round(si, 4)
            single_case_gt_metrics["multi_mean_dice"] = round(md, 4)
            gt_cols[1].metric("Solid Bone Dice / IoU (excl. 13)", f"{sd:.4f} / {si:.4f}")
            gt_cols[2].metric("19-Class Mean Dice", f"{md:.4f}")
            tp_fp_fn_pred, tp_fp_fn_gt = pred_solid, gt_solid

        if tp_fp_fn_pred is not None and tp_fp_fn_gt is not None:
            if st.checkbox("Show TP (green) / FP (red) / FN (blue) Overlay", value=False):
                tp_ov = render_tp_fp_fn_overlay(img_gray, tp_fp_fn_pred, tp_fp_fn_gt)
                st.image(cv2.cvtColor(tp_ov, cv2.COLOR_BGR2RGB), caption="TP (Green) | FP (Red) | FN (Blue)", use_container_width=True)

# Full Held-Out Test Validation Dashboard Panel (from outputs/evaluation/)
val_summary_data, df_val_cls, df_val_time = _load_validation_artifacts()
if val_summary_data is not None and val_summary_data.get("aggregates"):
    with st.expander("📈 Model Held-Out Validation Metrics, Per-Class Table & Timing", expanded=False):
        if not DATA_PELVIS_V5.exists():
            st.info("Dataset not available in this deployment — displaying pre-computed held-out test metrics.")
        aggs = val_summary_data["aggregates"]
        vc1, vc2, vc3, vc4 = st.columns(4)
        for col, title, key in [
            (vc1, "Binary U-Net Dice", "unet_binary_dice"),
            (vc2, "Binary U-Net IoU", "unet_binary_iou"),
            (vc3, "19-Class Mean Dice", "multi_mean_dice"),
            (vc4, "Baseline Otsu Dice", "baseline_dice"),
        ]:
            a = aggs.get(key) or {}
            if a.get("mean") is not None:
                col.metric(title, f"{a['mean']:.4f} ± {a.get('std', 0):.4f}")

        chart_p = EVAL_DIR / "unet_vs_baseline.png"
        c_left, c_right = st.columns(2)
        with c_left:
            if chart_p.exists():
                st.image(str(chart_p), caption="U-Net vs Classical Baseline", use_container_width=True)
        with c_right:
            if df_val_time is not None and not df_val_time.empty:
                st.markdown("**Stage Timing (ms)**")
                st.dataframe(df_val_time, use_container_width=True, hide_index=True)

        if df_val_cls is not None and not df_val_cls.empty:
            st.markdown("**19-Class Per-Structure Results (Background Excluded)**")
            st.dataframe(df_val_cls, use_container_width=True, hide_index=True)

# 10. Downloads: Extended PDF report AND CSV (in-memory BytesIO / temp context)
st.divider()
st.subheader("10. Downloads (PDF Report & CSV Export)")
include_val_pdf = st.checkbox(
    "Include Held-Out Test Validation Summary in PDF Report",
    value=(val_summary_data is not None),
)
d1, d2 = st.columns(2)

with d1:
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = str(Path(tmp_dir) / f"Radiology_Report_{case_id}.pdf")
        generate_pdf_report(
            output_pdf_path=pdf_path,
            image_id=case_id,
            orig_bgr=orig_bgr,
            color_map_bgr=multi_overlay,
            triptych_bgr=triptych_bgr,
            class_stats=stats,
            total_bone_pct=analysis["bone_pct"],
            model_name="Radiology AI CAD Workstation",
            qa_results=qa_results,
            femur_rois=rois,
            pixel_spacing_mm=pixel_spacing,
            preprocessing_info=artefact_rep,
            confidence_info=seg["confidence"],
            roi_measurements=rois,
            reviewer_decision=active_rev,
            include_advanced_nsa=owner_unlocked,
            validation_summary=val_summary_data if include_val_pdf else None,
        )
        pdf_bytes = Path(pdf_path).read_bytes()

    st.download_button(
        label="📑 Download PDF Medical Report",
        data=pdf_bytes,
        file_name=f"Radiology_Report_{case_id}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

with d2:
    csv_rows = build_case_csv_rows(
        case_id,
        analysis,
        reviewer_record=active_rev,
        include_owner_features=owner_unlocked,
        validation_summary=val_summary_data,
        single_case_gt_metrics=single_case_gt_metrics,
    )
    csv_buf = io.BytesIO(pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8"))
    st.download_button(
        label="📊 Download Measurements & Review CSV",
        data=csv_buf.getvalue(),
        file_name=f"{case_id}_measurements_and_review.csv",
        mime="text/csv",
        use_container_width=True,
    )
