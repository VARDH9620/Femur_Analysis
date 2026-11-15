"""
Module 6 - Streamlit research dashboard.

Run with:  streamlit run app.py

Research-use image-analysis prototype. Not intended for clinical
diagnosis. See config/settings.py DISCLAIMER.
"""

import os
import tempfile
import uuid

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from classical import settings
from classical import pipeline, visualization
from classical.preprocessing import read_image, to_grayscale, to_uint8

st.set_page_config(page_title="Proximal Femur Analysis", layout="wide")
st.title("Automated Proximal-Femur Image Analysis")
st.warning(
    "**Research-use image-analysis prototype.** Not intended for clinical "
    "diagnosis. No BMD, T-score or osteoporosis classification is produced. "
    "Measurements are in pixels or dimensionless ratios unless valid DICOM "
    "pixel spacing or a calibration marker is available.")

with st.sidebar:
    st.header("Processing options")
    run_exports = st.checkbox("Generate PDF + CSV exports", value=True)
    show_intermediate = st.checkbox("Show all intermediate images", value=True)

uploaded = st.file_uploader("Upload AP hip radiograph (PNG / JPG / DICOM)",
                            type=["png", "jpg", "jpeg", "bmp", "dcm"])

if uploaded is not None:
    suffix = os.path.splitext(uploaded.name)[1].lower()
    tmp_path = os.path.join(tempfile.gettempdir(), "pfa_" + uuid.uuid4().hex[:8] + suffix)
    with open(tmp_path, "wb") as fh:
        fh.write(uploaded.getbuffer())

    image_id = "upl-" + uuid.uuid4().hex[:6]
    with st.spinner("Running analysis pipeline..."):
        if suffix == ".dcm":
            raw, meta = read_image(tmp_path)
            gray8 = to_uint8(to_grayscale(raw))
        else:
            raw = cv2.imread(tmp_path, cv2.IMREAD_UNCHANGED)
            if raw is None:
                st.error("Unable to read the uploaded image.")
                st.stop()
            gray8 = to_uint8(to_grayscale(raw))
        results = pipeline.analyse_image(gray8, image_id=image_id,
                                         run_exports=run_exports)

    # ---------------- header cards -------------------------------------
    left_det = results["detections"].get("Left")
    right_det = results["detections"].get("Right")
    c1, c2, c3 = st.columns(3)
    c1.metric("Left proximal femur",
              "Detected" if left_det else "N.A.",
              ("conf %.2f" % left_det["confidence"]) if left_det else None)
    c2.metric("Right proximal femur",
              "Detected" if right_det else "N.A.",
              ("conf %.2f" % right_det["confidence"]) if right_det else None)
    c3.metric("Quality status", results["quality"]["quality_status"],
              "sharpness %.0f" % results["quality"]["sharpness_laplacian_var"])

    # ---------------- images -------------------------------------------
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original image")
        st.image(gray8, use_container_width=True, clamp=True)
    with col2:
        st.subheader("Preprocessed (grayscale + CLAHE + denoise)")
        st.image(results["preprocessed"], use_container_width=True,
                 clamp=True)

    st.subheader("Localisation")
    st.image(cv2.cvtColor(cv2.imread(results["figures"]["detection"]),
                          cv2.COLOR_BGR2RGB), use_container_width=True)
    for w in results["warnings"]:
        st.caption("Warning: " + w)

    # ---------------- per-side analysis --------------------------------
    for side in ("Left", "Right"):
        res = results["sides"].get(side, {})
        with st.expander("%s proximal femur - %s" % (side, res.get("status",
                                                                  "N.A.")),
                         expanded=(results["sides"].get(side, {})
                                   .get("status") == "OK")):
            if res.get("status") != "OK":
                st.info("This side was skipped (not detected or empty "
                        "segmentation). A value is reported as unavailable "
                        "rather than estimated.")
                continue
            if show_intermediate:
                fc1, fc2 = st.columns(2)
                fc1.image(res["figures"]["mask"], use_container_width=True)
                fc2.image(res["figures"]["rois"], use_container_width=True)
                fc1.image(res["figures"]["contours"], use_container_width=True)
                fc2.image(res["figures"]["nsa"], use_container_width=True)
            from classical.structural_analysis import MEASUREMENT_ROWS
            rows = []
            for key, label, unit in MEASUREMENT_ROWS:
                value = res["measurements"].get(key)
                rows.append({"Measurement": label,
                             "Value": "" if value is None else "%.4f" % value,
                             "Unit": unit})
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         hide_index=True)

    # ---------------- side comparison -----------------------------------
    st.subheader("Side comparison")
    meas = {s: (results["sides"].get(s, {}).get("measurements") or {})
            for s in ("Left", "Right")}
    compare_keys = ["femoral_head_radius_px", "femoral_neck_width_px",
                    "neck_shaft_angle_deg", "cortical_width_ratio",
                    "edge_density", "skeleton_density",
                    "glcm_contrast", "entropy_bits", "porosity_proxy_percent"]
    cmp_rows = []
    from classical.structural_analysis import MEASUREMENT_ROWS
    label_of = {k: l for k, l, _ in MEASUREMENT_ROWS}
    unit_of = {k: u for k, _, u in MEASUREMENT_ROWS}
    for k in compare_keys:
        lv, rv = meas["Left"].get(k), meas["Right"].get(k)
        diff = (abs(lv - rv) if (lv is not None and rv is not None) else None)
        cmp_rows.append({
            "Parameter": label_of[k],
            "Left (patient)": "" if lv is None else "%.4f" % lv,
            "Right (patient)": "" if rv is None else "%.4f" % rv,
            "|L-R|": "" if diff is None else "%.4f" % diff,
            "Unit": unit_of[k]})
    st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True,
                 hide_index=True)

    # ---------------- exports --------------------------------------------
    if results["exports"]:
        st.subheader("Downloads")
        ec1, ec2 = st.columns(2)
        with open(results["exports"]["csv"], "rb") as fh:
            ec1.download_button("Download CSV measurements", fh,
                                file_name="Femur_Measurements.csv",
                                mime="text/csv")
        with open(results["exports"]["pdf"], "rb") as fh:
            ec2.download_button("Download PDF research report", fh,
                                file_name="Femur_Analysis_Report.pdf",
                                mime="application/pdf")

    st.caption(settings.DISCLAIMER)
else:
    st.info("Upload an AP hip radiograph to begin. The pipeline runs "
            "preprocessing, side-specific localisation, segmentation, ROI "
            "extraction, structural/texture analysis and exports.")
