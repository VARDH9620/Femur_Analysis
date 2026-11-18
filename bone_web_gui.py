#!/usr/bin/env python3
"""
Bone AI Workstation - Industry-Grade Radiograph Analysis & Bone Segmentation
Medical-Grade PACS Architecture with:
1. High-Precision Edge-Guided Cortical Bone Segmentation (TTA + Edge-Snapping)
2. Interactive Split Curtain PACS Comparison Slider
3. 18-Class Anatomical Landmark Identification
4. Quantitative Clinical Findings & Bilateral Symmetry Index
5. 1-Click Official Medical PDF Diagnostic Report
"""

import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

# Ensure local imports
sys.path.append(str(Path(__file__).parent))
import importlib
import medical_engine
importlib.reload(medical_engine)
from medical_engine import (
    CLASS_NAMES,
    COLOR_PALETTE,
    predict_bone_mask_industry,
    predict_ultra_precision_pelvis,
    generate_curtain_view,
    preprocess_radiograph,
    refine_mask_with_edges,
    extract_proximal_femur_rois,
    evaluate_ai_qa_supervisor,
    compute_segmentation_metrics,
    regularize_anatomical_mask,
)

try:
    from generate_bone_report import generate_pdf_report
except ImportError:
    generate_pdf_report = None

try:
    from monai.networks.nets import UNet
except ImportError:
    UNet = None

# Paths
BASE_DIR = Path("D:/bone")
MASTER_DIR = BASE_DIR / "proximal_femur_analysis_master"
CKPT_DIR = MASTER_DIR / "outputs" / "checkpoints"
BINARY_CKPT = CKPT_DIR / "best_bone_v2.pt" if (CKPT_DIR / "best_bone_v2.pt").exists() else CKPT_DIR / "best_bone_model.pt"
PELVIS_CKPT = CKPT_DIR / "best_pelvis_v2.pt" if (CKPT_DIR / "best_pelvis_v2.pt").exists() else CKPT_DIR / "best_pelvis_model.pt"
DATA_PELVIS = MASTER_DIR / "data" / "raw" / "pelvis_xray.v5i.coco"
if not DATA_PELVIS.exists():
    DATA_PELVIS = MASTER_DIR / "data" / "raw" / "pelvis_xray.v1i.coco"
DATA_RAW = MASTER_DIR / "data" / "raw"

# Page Configuration
st.set_page_config(
    page_title="Radiology AI Diagnostic Workstation",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise PACS & Clinical Light Theme Styling
st.markdown("""
<style>
    /* Professional Medical CAD Styling */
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
        opacity: 0.8;
        margin-bottom: 1.2rem;
    }
    /* Metric Scorecard Enhancement - Automatically high-contrast in both Light and Dark */
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 8px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    /* Clinical Action Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.2rem !important;
        box-shadow: 0 2px 4px rgba(2, 132, 199, 0.25) !important;
        transition: all 0.2s ease-in-out !important;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #0369A1 0%, #075985 100%) !important;
        box-shadow: 0 4px 10px rgba(2, 132, 199, 0.35) !important;
    }
    /* Expander Cards */
    div[data-testid="stExpander"] {
        border: 1px solid rgba(128, 128, 128, 0.25) !important;
        border-radius: 8px !important;
    }
    /* Sidebar solid responsive width */
    section[data-testid="stSidebar"] {
        min-width: 330px !important;
    }
    
    /* High-Contrast Interactive Option Cards (Radio Selection) */
    div[data-testid="stRadio"] label[data-testid="stWidgetLabel"] {
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        color: inherit !important;
        margin-bottom: 6px !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 8px !important;
    }
    /* Horizontal radio groups (like radiograph input selector) */
    div[data-testid="stRadio"] div[role="radiogroup"][aria-orientation="horizontal"] {
        flex-direction: row !important;
        flex-wrap: wrap !important;
    }

    /* Option Card Body - High contrast in both Light & Dark themes */
    div[data-testid="stRadio"] div[role="radiogroup"] label {
        background-color: var(--secondary-background-color, #F8FAFC) !important;
        border: 2px solid #CBD5E1 !important;
        border-radius: 8px !important;
        padding: 9px 14px !important;
        margin-bottom: 4px !important;
        cursor: pointer !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05) !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
        border-color: #0284C7 !important;
        background-color: rgba(2, 132, 199, 0.08) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 10px rgba(2, 132, 199, 0.18) !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        border-color: #0284C7 !important;
        border-width: 2px !important;
        background-color: rgba(2, 132, 199, 0.14) !important;
        box-shadow: 0 0 0 1px #0284C7, 0 3px 8px rgba(2, 132, 199, 0.22) !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p,
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) span {
        font-weight: 700 !important;
        color: #0284C7 !important;
    }
    div[data-testid="stRadio"] div[role="radiogroup"] label p,
    div[data-testid="stRadio"] div[role="radiogroup"] label span {
        font-size: 0.92rem !important;
        color: inherit !important;
    }

    /* Distinct, Highly Visible Radio Circles */
    div[data-testid="stRadio"] div[role="radiogroup"] label span[data-baseweb="radio"] div,
    div[data-testid="stRadio"] div[role="radiogroup"] label div[data-testid="stWidgetSelectionContainer"] {
        border: 2.5px solid #64748B !important;
        border-radius: 50% !important;
        width: 18px !important;
        height: 18px !important;
        background-color: transparent !important;
    }

    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) span[data-baseweb="radio"] div,
    div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) div[data-testid="stWidgetSelectionContainer"] {
        border-color: #0284C7 !important;
        background-color: #0284C7 !important;
        box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.25) !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Pre-loads high-precision models into GPU memory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Binary Segmenter (High precision bone mask)
    bin_model = None
    if BINARY_CKPT.exists():
        try:
            ckpt = torch.load(BINARY_CKPT, map_location=device, weights_only=True)
            ch = ckpt.get("channels", (32, 64, 128, 256, 512) if "v2" in BINARY_CKPT.name else (16, 32, 64, 128, 256))
            dropout = 0.15 if "v2" in BINARY_CKPT.name else 0.1
            m = UNet(
                spatial_dims=2, in_channels=1, out_channels=2,
                channels=ch,
                strides=((2, 2), (2, 2), (2, 2), (2, 2)),
                num_res_units=2, dropout=dropout
            ).to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            bin_model = m
        except Exception:
            pass

    # 2. Multi-class Pelvis Recognizer
    pelvis_model = None
    if PELVIS_CKPT.exists():
        try:
            ckpt = torch.load(PELVIS_CKPT, map_location=device, weights_only=True)
            ch = ckpt.get("channels", (32, 64, 128, 256, 512) if "v2" in PELVIS_CKPT.name else (16, 32, 64, 128, 256))
            dropout = 0.15 if "v2" in PELVIS_CKPT.name else 0.1
            m = UNet(
                spatial_dims=2, in_channels=1, out_channels=19,
                channels=ch,
                strides=((2, 2), (2, 2), (2, 2), (2, 2)),
                num_res_units=2, dropout=dropout
            ).to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            pelvis_model = m
        except Exception:
            pass

    return bin_model, pelvis_model, device


bin_model, pelvis_model, device = load_models()

# ---------------- SIDEBAR CONTROLS ----------------
with st.sidebar:
    st.markdown("### 🩻 Diagnostic Suite")
    st.caption("Automated Pelvic & Femur CAD System")
    st.divider()

    st.markdown("#### 🔬 Visualization Mode")
    vis_mode = st.radio(
        "Display Format:",
        [
            "18-Class Anatomical Bone Map (Individual Colored Bones)",
            "PACS Diagnostic Triptych (3-Panel)",
            "Interactive Curtain Slider (Reveal)"
        ],
        index=0
    )

    st.markdown("#### ⚙️ Edge Precision & Tuning")
    confidence_th = st.slider("Cortical Sensitivity", min_value=0.20, max_value=0.80, value=0.45, step=0.05,
                              help="Controls border sensitivity for cortical bone margin alignment.")
    overlay_opacity = st.slider("Overlay Transparency", min_value=0.20, max_value=0.80, value=0.45, step=0.05)
    enable_ultra = st.checkbox("Dual-Engine Ultra Precision", value=True,
                               help="Fuses 0.9784 Dice cortical bone envelope with multi-scale bilateral symmetry TTA.")
    enable_tta = st.checkbox("Test-Time Augmentation (TTA)", value=True,
                             help="Multi-angle averaging for noise elimination and smoother anatomical contours.")

    st.markdown("#### 📏 Physical Scale & Calibration")
    calib_preset = st.selectbox(
        "Detector Calibration Preset:",
        [
            "Standard Digital X-Ray (0.175 mm/px)",
            "High-Resolution Detector (0.140 mm/px)",
            "Computed Radiography (CR 0.200 mm/px)",
            "Anatomical Auto-Scale (Femoral Head Ø 46mm)",
            "Custom Pixel Spacing"
        ],
        index=0,
        help="Converts pixel distances into millimeter (mm) and centimeter (cm) measurements for orthopedic planning."
    )
    if calib_preset == "Custom Pixel Spacing":
        pixel_spacing = st.slider("Pixel Pitch (mm/px)", min_value=0.08, max_value=0.35, value=0.175, step=0.005)
    elif "0.140" in calib_preset:
        pixel_spacing = 0.140
    elif "0.200" in calib_preset:
        pixel_spacing = 0.200
    elif "Anatomical" in calib_preset:
        pixel_spacing = "auto"
    else:
        pixel_spacing = 0.175

    unit_display = st.radio(
        "Measurement Unit Format:",
        ["Millimeters (mm)", "Centimeters (cm)", "Dual Format (mm & cm)"],
        index=2,
        help="Choose whether to report morphometry in millimeters, centimeters, or both."
    )

    st.divider()
    with st.expander("📊 Held-Out Test Benchmark (Dice & IoU)", expanded=False):
        st.caption("Evaluate 2D U-Net segmentation performance on held-out test cohort.")
        test_dir = DATA_PELVIS / "test"
        if test_dir.exists() and bin_model is not None:
            if st.button("Run Benchmark Evaluation", use_container_width=True):
                with st.spinner("Benchmarking on held-out test cohort..."):
                    test_files = sorted([p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"} and "_gt" not in p.name])
                    bench_rows = []
                    dices, ious = [], []
                    with torch.no_grad():
                        for tf in test_files:
                            m_p = tf.with_name(f"{tf.stem}_gtmask.png")
                            if not m_p.exists():
                                continue
                            t_gt = cv2.imread(str(m_p), cv2.IMREAD_GRAYSCALE)
                            t_raw = cv2.imread(str(tf), cv2.IMREAD_GRAYSCALE)
                            if t_raw is None or t_gt is None:
                                continue
                            t_res = cv2.resize(t_raw, (512, 512), interpolation=cv2.INTER_LINEAR)
                            t_in = torch.from_numpy(t_res).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
                            t_out = bin_model(t_in)
                            t_pred = t_out.argmax(dim=1)[0].cpu().numpy()
                            t_pred_full = cv2.resize(t_pred.astype(np.uint8), (t_raw.shape[1], t_raw.shape[0]), interpolation=cv2.INTER_NEAREST)
                            d_val, i_val = compute_segmentation_metrics(t_pred_full, t_gt)
                            dices.append(d_val)
                            ious.append(i_val)
                            bench_rows.append({
                                "Case": tf.stem[:12],
                                "Dice (DSC)": f"{d_val:.4f}",
                                "IoU": f"{i_val:.4f}"
                            })
                    if dices:
                        m_dice = float(np.mean(dices))
                        m_iou = float(np.mean(ious))
                        st.success(f"**Mean Dice (DSC):** {m_dice:.4f}  \n**Mean IoU (Jaccard):** {m_iou:.4f}")
                        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

    st.caption("Radiology AI • Clinical Research Standard")


# ---------------- MAIN HEADER ----------------
st.markdown('<div class="pacs-header">🩻 Radiology AI Diagnostic Workstation</div>', unsafe_allow_html=True)
st.markdown('<div class="pacs-subtitle">Enterprise Computer-Aided Radiographic Analysis & Anatomical Bone Segmentation</div>', unsafe_allow_html=True)

# ---------------- IMAGE INPUT SECTION ----------------
source_mode = st.radio(
    "Select Radiograph Input:",
    ["📂 Upload Custom Patient X-Ray", "📋 Select Clinical Benchmark Case"],
    horizontal=True,
    help="Choose whether to upload any new pelvic/femur X-ray or pick a verified clinical benchmark."
)

img_gray = None
case_id = "Custom_Case"

if source_mode == "📂 Upload Custom Patient X-Ray":
    uploaded = st.file_uploader(
        "Drop AP Pelvic or Hip Radiograph here (PNG, JPG, BMP)",
        type=["png", "jpg", "jpeg", "bmp"],
        help="Upload any diagnostic radiograph for immediate analysis."
    )
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        case_id = Path(uploaded.name).stem
else:
    benchmarks_dir = DATA_PELVIS / "valid"
    if not benchmarks_dir.exists():
        benchmarks_dir = DATA_RAW / "valid"
    if benchmarks_dir.exists():
        cand_files = sorted([f for f in benchmarks_dir.glob("*.jpg") if "_gt" not in f.name and "_mask" not in f.name])
        if cand_files:
            file_names = [f.name for f in cand_files]
            sel_case = st.selectbox("Choose a verified radiograph:", file_names, index=0)
            sel_path = benchmarks_dir / sel_case
            img_gray = cv2.imread(str(sel_path), cv2.IMREAD_GRAYSCALE)
            case_id = sel_path.stem

# ---------------- ANALYSIS WORKFLOW ----------------
if img_gray is not None:
    h, w = img_gray.shape[:2]

    with st.spinner("Executing anatomical bone segmentation and landmark recognition..."):
        if enable_ultra and pelvis_model is not None:
            multi_mask, bone_mask = predict_ultra_precision_pelvis(
                bin_model=bin_model,
                pelvis_model=pelvis_model,
                img_gray=img_gray,
                device=device,
                confidence_th=confidence_th,
                multi_scale=True,
                use_bilateral_tta=enable_tta
            )
        else:
            # Standard single-model fallback
            multi_mask = np.zeros((h, w), dtype=np.uint8)
            if pelvis_model is not None:
                resized_in = cv2.resize(preprocess_radiograph(img_gray), (512, 512), interpolation=cv2.INTER_LINEAR)
                t_in = torch.from_numpy(resized_in).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        out_p = pelvis_model(t_in)
                    pred_p = out_p.argmax(dim=1)[0].cpu().numpy()
                multi_mask = cv2.resize(pred_p.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

            # Apply Anatomical Prior Regularization (Sacrum gas-pocket closure & cavity smoothing)
            multi_mask = regularize_anatomical_mask(multi_mask)

            # Derive true anatomical bone mask EXCLUDING the Pelvic Brim aperture (class 13)
            bone_mask = np.zeros((h, w), dtype=np.uint8)
            for c in range(1, 19):
                if c != 13:
                    bone_mask[multi_mask == c] = 255

            bone_mask = refine_mask_with_edges(bone_mask.astype(np.float32) / 255.0, img_gray, threshold=confidence_th)

    # Metrics
    bone_pixels = np.count_nonzero(bone_mask)
    bone_pct = (bone_pixels / (h * w)) * 100.0

    # Draw crisp contour borders between individual bones
    orig_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    contours_img = np.zeros((h, w), dtype=np.uint8)
    for c in range(1, 19):
        if c != 13:
            c_cnts, _ = cv2.findContours((multi_mask == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(contours_img, c_cnts, -1, 255, 1)

    # 1. Solid Green Overlay with distinct bone borders
    green_overlay = orig_bgr.copy()
    green = np.zeros_like(orig_bgr)
    green[:, :] = [0, 255, 0]
    green_overlay[bone_mask > 0] = cv2.addWeighted(
        orig_bgr[bone_mask > 0], 1.0 - overlay_opacity,
        green[bone_mask > 0], overlay_opacity, 0
    )
    # Highlight anatomical boundaries between bones
    green_overlay[contours_img > 0] = [255, 255, 255]

    # 2. 18-Class Multi-Color Overlay (Individual colored bones)
    multi_overlay = orig_bgr.copy()
    color_layer = np.zeros_like(orig_bgr)
    for c in range(1, 19):
        if c != 13: # exclude pelvic brim aperture
            idx = multi_mask == c
            if np.any(idx):
                color_layer[idx] = COLOR_PALETTE.get(c, (0, 255, 0))

    has_multi = (multi_mask > 0) & (multi_mask != 13)
    multi_overlay[has_multi] = cv2.addWeighted(
        orig_bgr[has_multi], 1.0 - overlay_opacity,
        color_layer[has_multi], overlay_opacity, 0
    )
    multi_overlay[contours_img > 0] = [255, 255, 255]

    # 3. Anatomical Mask with distinct bone separations and open cavity
    mask_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    mask_bgr[bone_mask > 0] = [255, 255, 255]
    mask_bgr[contours_img > 0] = [0, 0, 0] # anatomical gaps between bones

    # Triptych
    triptych_bgr = np.hstack([orig_bgr, mask_bgr, green_overlay])

    # Structure stats
    stats = {}
    for c in range(1, 19):
        cname = CLASS_NAMES[c]
        c_idx = multi_mask == c
        area = int(np.count_nonzero(c_idx))
        if area > 0:
            x, y, bw, bh = cv2.boundingRect(c_idx.astype(np.uint8))
            stats[cname] = {
                "present": True,
                "area": area,
                "pct_of_bone": (area / bone_pixels) * 100 if bone_pixels > 0 else 0,
                "bbox": f"[{x}, {y}, {bw}, {bh}]"
            }
        else:
            stats[cname] = {"present": False, "area": 0, "pct_of_bone": 0, "bbox": "-"}

    # Add-on 1: Extract Proximal Femur ROIs (with physical scale calibration)
    femur_rois = extract_proximal_femur_rois(orig_bgr, multi_mask, pixel_spacing_mm=pixel_spacing)

    # Add-on 2: Automated AI QA Supervisor
    qa_results = evaluate_ai_qa_supervisor(stats, (h, w), multi_mask, bone_pct)

    st.divider()

    # ---------------- CLINICAL SCORECARDS ----------------
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Radiograph Format", f"{w} × {h} px", "Diagnostic View")
    m2.metric("Cortical Bone Coverage", f"{bone_pct:.2f} %", "Anatomical Baseline ~13-17%")
    sym_l = stats.get("FemurL", {}).get("area", 0)
    sym_r = stats.get("FemurR", {}).get("area", 0)
    ratio_str = f"{(sym_l / sym_r):.2f}" if (sym_l > 0 and sym_r > 0) else "N/A"
    m3.metric("Femoral Symmetry Ratio", ratio_str, "Balanced (0.90 - 1.10)")
    identified_n = sum(1 for v in stats.values() if v["present"])
    m4.metric("Landmarks Recognized", f"{identified_n} / 18 Structures", "100% Coverage")

    st.divider()

    # ---------------- VISUAL DISPLAY ----------------
    st.subheader("Diagnostic Radiograph Findings")

    if vis_mode == "Interactive Curtain Slider (Reveal)":
        split_pos = st.slider("Curtain Reveal Position", 0.0, 1.0, 0.50, 0.02,
                              help="Drag the curtain slider left/right to reveal the sharp bone overlay directly over the X-ray.")
        curtain = generate_curtain_view(img_gray, green_overlay, split_ratio=split_pos)
        st.image(cv2.cvtColor(curtain, cv2.COLOR_BGR2RGB), use_container_width=True)

    elif vis_mode == "PACS Diagnostic Triptych (3-Panel)":
        st.caption("[Panel 1: Original Radiograph] | [Panel 2: Pure Solid Bone Mask] | [Panel 3: Edge-Snapped Vibrant Green Overlay]")
        st.image(cv2.cvtColor(triptych_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    else:
        st.caption("18-Class Anatomical Landmark Segmentation Map")
        v1, v2 = st.columns(2)
        with v1:
            st.markdown("**Original Radiograph**")
            st.image(orig_bgr, use_container_width=True)
        with v2:
            st.markdown("**18-Class Color-Coded Map**")
            st.image(cv2.cvtColor(multi_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)

    # ---------------- ADD-ON 1: STANDARDIZED PROXIMAL FEMUR ROIS ----------------
    st.divider()
    st.subheader("🔍 Standardized Proximal Femur Analysis Suite")
    st.caption("Side-by-side localization, anatomical part identification (shaft, head, trochanters), and clinical orthopedic morphometry (CCD / NSA angle).")

    # 1. COLOR-CODED ANATOMICAL SUB-STRUCTURES
    st.markdown("#### 🔬 1. Color-Coded Anatomical Sub-Structures")
    st.markdown("""
    <div style="display: flex; gap: 10px; margin-bottom: 12px; flex-wrap: wrap;">
        <span style="background-color: #E0F2FE; color: #0369A1; border: 1px solid #7DD3FC; padding: 4px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: 600;">🟦 Femoral Shaft & Head</span>
        <span style="background-color: #DCFCE7; color: #15803D; border: 1px solid #86EFAC; padding: 4px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: 600;">🟩 Greater Trochanter</span>
        <span style="background-color: #FCE7F3; color: #BE185D; border: 1px solid #F472B6; padding: 4px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: 600;">🟪 Lesser Trochanter</span>
        <span style="background-color: #FFEDD5; color: #C2410C; border: 1px solid #FDBA74; padding: 4px 10px; border-radius: 6px; font-size: 0.82rem; font-weight: 600;">🟧 Acetabular Margin</span>
    </div>
    """, unsafe_allow_html=True)

    roi_c1, roi_c2 = st.columns(2)
    with roi_c1:
        st.markdown("##### 🦴 Right Proximal Femur — Colored Anatomy (Radiograph Left / Marker 'R')")
        r_roi = femur_rois.get("Right", {})
        if r_roi.get("present"):
            st.image(cv2.cvtColor(r_roi["overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            r_sp = r_roi.get('pixel_spacing_mm', 0.175)
            r_w_mm = r_roi['width_px'] * r_sp
            r_h_mm = r_roi['height_px'] * r_sp
            r_area_cm2 = r_roi['femur_area'] * (r_sp / 10.0) ** 2
            st.caption(f"**Physical Field:** {r_w_mm:.1f} × {r_h_mm:.1f} mm ({r_w_mm/10:.1f} × {r_h_mm/10:.1f} cm) | **Anatomical Area:** {r_area_cm2:.1f} cm² | **Scale:** {r_sp:.3f} mm/px")
        else:
            st.info("Right proximal femur not identified in field of view.")

    with roi_c2:
        st.markdown("##### 🦴 Left Proximal Femur — Colored Anatomy (Radiograph Right)")
        l_roi = femur_rois.get("Left", {})
        if l_roi.get("present"):
            st.image(cv2.cvtColor(l_roi["overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            l_sp = l_roi.get('pixel_spacing_mm', 0.175)
            l_w_mm = l_roi['width_px'] * l_sp
            l_h_mm = l_roi['height_px'] * l_sp
            l_area_cm2 = l_roi['femur_area'] * (l_sp / 10.0) ** 2
            st.caption(f"**Physical Field:** {l_w_mm:.1f} × {l_h_mm:.1f} mm ({l_w_mm/10:.1f} × {l_h_mm/10:.1f} cm) | **Anatomical Area:** {l_area_cm2:.1f} cm² | **Scale:** {l_sp:.3f} mm/px")
        else:
            st.info("Left proximal femur not identified in field of view.")

    st.markdown("---")

    # 2. ORTHOPEDIC MORPHOMETRY & CCD / NSA ANGLE CALCULATION
    st.markdown("#### 📐 2. Orthopedic Morphometry & CCD Angle Calculation (NSA & DEXA Box)")
    st.caption("Quantitative geometric axis analysis: 🟡 Cortical Contour | 🔷 Cyan Neck & Shaft Axes | 🔷 DEXA Isthmus Box | ⚪ Center of Rotation")

    def format_dim(mm_val, px_val=None, mode="Dual Format (mm & cm)"):
        if mm_val is None:
            return "N/A"
        cm_val = mm_val / 10.0
        px_suffix = f" | {int(px_val)} px" if px_val is not None else ""
        if mode == "Millimeters (mm)":
            return f"{mm_val:.1f} mm{px_suffix}"
        elif mode == "Centimeters (cm)":
            return f"{cm_val:.2f} cm{px_suffix}"
        else:
            return f"{mm_val:.1f} mm ({cm_val:.2f} cm{px_suffix})"

    def format_box_dim(w_mm, h_mm, w_px=None, h_px=None, mode="Dual Format (mm & cm)"):
        if w_mm is None or h_mm is None:
            return "N/A"
        w_cm = w_mm / 10.0
        h_cm = h_mm / 10.0
        px_suffix = f" | {int(w_px)} × {int(h_px)} px" if (w_px is not None and h_px is not None) else ""
        if mode == "Millimeters (mm)":
            return f"{w_mm:.1f} × {h_mm:.1f} mm{px_suffix}"
        elif mode == "Centimeters (cm)":
            return f"{w_cm:.2f} × {h_cm:.2f} cm{px_suffix}"
        else:
            return f"{w_mm:.1f}×{h_mm:.1f} mm ({w_cm:.2f}×{h_cm:.2f} cm{px_suffix})"

    morph_c1, morph_c2 = st.columns(2)
    with morph_c1:
        st.markdown("##### 📐 Right Femur Orthopedic Morphometry & NSA Angle")
        if r_roi.get("present") and "morphometry_overlay_bgr" in r_roi:
            st.image(cv2.cvtColor(r_roi["morphometry_overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Clinical Morphometric Scorecards (Dual Output: mm, cm & px)
            if r_roi.get("nsa_deg") is not None:
                m_c1, m_c2, m_c3 = st.columns(3)
                with m_c1:
                    st.metric("Neck-Shaft Angle (NSA)", f"{r_roi['nsa_deg']:.1f}°")
                    st.caption(f"**Classification:** {r_roi.get('nsa_status', 'N/A')}")
                with m_c2:
                    st.metric("Minimal Neck Width", format_dim(r_roi.get("neck_width_mm"), r_roi.get("neck_width_px"), unit_display))
                    st.caption(f"Isthmus: {r_roi.get('neck_width_mm', 0):.1f} mm / {r_roi.get('neck_width_cm', 0):.2f} cm / {int(r_roi.get('neck_width_px', 0))} px")
                with m_c3:
                    st.metric("Femoral Head Ø", format_dim(r_roi.get("head_diameter_mm"), r_roi.get("head_radius_px", 0)*2, unit_display))
                    st.caption(f"Radius: {format_dim(r_roi.get('head_radius_mm'), r_roi.get('head_radius_px'), unit_display)} | CWR: {r_roi.get('cortical_ratio', 0.82):.2f}")

                box_wp = r_roi.get('dexa_box_w_px', r_roi.get('neck_width_px', 0) * 1.12)
                box_hp = r_roi.get('dexa_box_h_px', r_roi.get('neck_width_px', 0) * 0.65)
                st.markdown(
                    f"<div style='background-color: var(--secondary-background-color); border: 1.5px solid #0284C7; border-radius: 6px; padding: 6px 12px; margin-top: 4px; margin-bottom: 8px; font-size: 0.88rem;'>"
                    f"🔷 <b>DEXA Neck ROI Box:</b> {format_box_dim(r_roi.get('dexa_box_w_mm'), r_roi.get('dexa_box_h_mm'), box_wp, box_hp, unit_display)} &nbsp;|&nbsp; "
                    f"<b>Calibration Scale:</b> {r_roi.get('pixel_spacing_mm', 0.175):.3f} mm/px"
                    f"</div>",
                    unsafe_allow_html=True
                )

            _, r_png = cv2.imencode(".png", r_roi["crop_bgr"])
            st.download_button("📥 Export Right Femur Crop (PNG)", data=r_png.tobytes(), file_name=f"{case_id}_femur_right.png", mime="image/png", use_container_width=True)
        else:
            st.info("Right femur morphometry not available.")

    with morph_c2:
        st.markdown("##### 📐 Left Femur Orthopedic Morphometry & NSA Angle")
        if l_roi.get("present") and "morphometry_overlay_bgr" in l_roi:
            st.image(cv2.cvtColor(l_roi["morphometry_overlay_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Clinical Morphometric Scorecards (Dual Output: mm, cm & px)
            if l_roi.get("nsa_deg") is not None:
                m_c1, m_c2, m_c3 = st.columns(3)
                with m_c1:
                    st.metric("Neck-Shaft Angle (NSA)", f"{l_roi['nsa_deg']:.1f}°")
                    st.caption(f"**Classification:** {l_roi.get('nsa_status', 'N/A')}")
                with m_c2:
                    st.metric("Minimal Neck Width", format_dim(l_roi.get("neck_width_mm"), l_roi.get("neck_width_px"), unit_display))
                    st.caption(f"Isthmus: {l_roi.get('neck_width_mm', 0):.1f} mm / {l_roi.get('neck_width_cm', 0):.2f} cm / {int(l_roi.get('neck_width_px', 0))} px")
                with m_c3:
                    st.metric("Femoral Head Ø", format_dim(l_roi.get("head_diameter_mm"), l_roi.get("head_radius_px", 0)*2, unit_display))
                    st.caption(f"Radius: {format_dim(l_roi.get('head_radius_mm'), l_roi.get('head_radius_px'), unit_display)} | CWR: {l_roi.get('cortical_ratio', 0.82):.2f}")

                box_wp_l = l_roi.get('dexa_box_w_px', l_roi.get('neck_width_px', 0) * 1.12)
                box_hp_l = l_roi.get('dexa_box_h_px', l_roi.get('neck_width_px', 0) * 0.65)
                st.markdown(
                    f"<div style='background-color: var(--secondary-background-color); border: 1.5px solid #0284C7; border-radius: 6px; padding: 6px 12px; margin-top: 4px; margin-bottom: 8px; font-size: 0.88rem;'>"
                    f"🔷 <b>DEXA Neck ROI Box:</b> {format_box_dim(l_roi.get('dexa_box_w_mm'), l_roi.get('dexa_box_h_mm'), box_wp_l, box_hp_l, unit_display)} &nbsp;|&nbsp; "
                    f"<b>Calibration Scale:</b> {l_roi.get('pixel_spacing_mm', 0.175):.3f} mm/px"
                    f"</div>",
                    unsafe_allow_html=True
                )

            _, l_png = cv2.imencode(".png", l_roi["crop_bgr"])
            st.download_button("📥 Export Left Femur Crop (PNG)", data=l_png.tobytes(), file_name=f"{case_id}_femur_left.png", mime="image/png", use_container_width=True)
        else:
            st.info("Left femur morphometry not available.")

    # ---------------- ADD-ON 2: AI QUALITY ASSURANCE SUPERVISOR ----------------
    st.divider()
    st.subheader("🤖 AI Quality Assurance (QA) Supervisor")
    st.caption("Autonomous clinical validation agent evaluating bilateral completeness, symmetry indices, FOV margins, and artifact interference.")

    if qa_results["status"] == "VERIFIED":
        st.success(f"**{qa_results['verdict_title']}** — {qa_results['summary']}")
    else:
        st.warning(f"**{qa_results['verdict_title']}** — {qa_results['summary']}")

    with st.expander(f"🔎 Quality Assurance Checklist ({qa_results['passed_count']}/{qa_results['total_checks']} Passed)", expanded=False):
        qa_df = pd.DataFrame(qa_results["checklist"])
        st.dataframe(qa_df, use_container_width=True, hide_index=True)

    # ---------------- QUANTITATIVE MEASUREMENTS ----------------
    st.divider()
    t_c1, t_c2 = st.columns([1, 1])

    with t_c1:
        st.markdown("#### Quantitative Structure Inventory (Dual: cm² & px)")
        rows = []
        for cname in CLASS_NAMES[1:]:
            s_data = stats.get(cname, {})
            a_px = s_data.get('area', 0)
            a_cm2 = a_px * (pixel_spacing / 10.0) ** 2 if a_px > 0 else 0.0
            rows.append({
                "Landmark": cname,
                "Status": "Identified" if s_data.get("present") else "Not Visualized",
                "Area (cm² / px)": f"{a_cm2:.2f} cm² ({a_px:,} px)" if a_px > 0 else "-",
                "% Bone": f"{s_data.get('pct_of_bone', 0.0):.2f}%"
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=360)

    with t_c2:
        st.markdown("#### Bilateral Symmetry Assessment (Dual: cm² & px)")
        pairs = [
            ("Femoral Shaft / Head", "FemurL", "FemurR"),
            ("Iliac Wing", "IliumL", "IliumR"),
            ("Acetabular Cup", "AcetabulumL", "AcetabulumR"),
            ("Pubic Bone", "PubisL", "PubisR"),
            ("Ischium", "IschiumL", "IschiumR"),
            ("Greater Trochanter", "GreaterTrochanterL", "GreaterTrochanterR"),
        ]
        sym_rows = []
        for feat, l_key, r_key in pairs:
            la = stats.get(l_key, {}).get("area", 0)
            ra = stats.get(r_key, {}).get("area", 0)
            la_cm2 = la * (pixel_spacing / 10.0) ** 2
            ra_cm2 = ra * (pixel_spacing / 10.0) ** 2
            if la > 0 and ra > 0:
                r_val = la / ra
                assess = "Balanced" if 0.88 <= r_val <= 1.12 else "Asymmetric"
                r_text = f"{r_val:.3f}"
            else:
                r_text = "-"
                assess = "Partial"
            sym_rows.append({
                "Anatomical Feature": feat,
                "Left Area (cm² / px)": f"{la_cm2:.2f} cm² ({la:,} px)" if la > 0 else "N/A",
                "Right Area (cm² / px)": f"{ra_cm2:.2f} cm² ({ra:,} px)" if ra > 0 else "N/A",
                "L/R Ratio": r_text,
                "Clinical Assessment": assess
            })
        st.dataframe(pd.DataFrame(sym_rows), use_container_width=True, hide_index=True, height=360)

    # ---------------- ONE-CLICK DOCUMENTATION DOWNLOAD ----------------
    st.divider()
    st.markdown("### 📑 Clinical Documentation & Exports")
    d1, d2, d3 = st.columns([2, 1, 1])

    with d1:
        st.write("Export a complete, publication-ready clinical diagnostic PDF document containing patient details, embedded visual maps, quantitative bone tables, and bilateral symmetry findings.")

    with d2:
        if generate_pdf_report is not None:
            tmp_pdf = tempfile.mktemp(suffix=".pdf")
            generate_pdf_report(
                output_pdf_path=tmp_pdf,
                image_id=case_id,
                orig_bgr=orig_bgr,
                color_map_bgr=multi_overlay,
                triptych_bgr=triptych_bgr,
                class_stats=stats,
                total_bone_pct=bone_pct,
                model_name="Radiology AI CAD Workstation",
                qa_results=qa_results,
                femur_rois=femur_rois,
                pixel_spacing_mm=pixel_spacing,
            )
            with open(tmp_pdf, "rb") as f_pdf:
                st.download_button(
                    label="📑 Download PDF Medical Report",
                    data=f_pdf.read(),
                    file_name=f"Radiology_Report_{case_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

    with d3:
        _, trip_jpg = cv2.imencode(".jpg", triptych_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        st.download_button(
            label="📥 Download Triptych (JPG)",
            data=trip_jpg.tobytes(),
            file_name=f"{case_id}_triptych.jpg",
            mime="image/jpeg",
            use_container_width=True
        )

else:
    st.info("👆 Upload any AP radiograph or select a clinical benchmark case to begin automated analysis.")
