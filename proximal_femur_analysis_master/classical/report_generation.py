"""
Module 6b - Research report export (CSV + PDF).

CSV follows the specification schema exactly; missing measurements are
written as empty cells, never as zeros. The PDF is a research report
generated with ReportLab and always carries the research-use disclaimer.
"""

import csv
import datetime
import os
import uuid

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from classical import settings

CSV_FIELDS = [
    ("report_id", "Unique report identifier"),
    ("image_id", "Anonymised image identifier"),
    ("side", "Left / Right"),
    ("detection_confidence", "Localisation confidence"),
    ("roi_x", "ROI x-coordinate"),
    ("roi_y", "ROI y-coordinate"),
    ("roi_width", "ROI width"),
    ("roi_height", "ROI height"),
    ("mask_area_pixels", "Segmentation area"),
    ("head_radius_pixels", "Head radius"),
    ("neck_width_pixels", "Neck width"),
    ("neck_shaft_angle_deg", "Neck-shaft angle"),
    ("cortical_ratio", "Cortical-width ratio"),
    ("edge_density", "Edge density"),
    ("skeleton_density", "Skeleton density"),
    ("orientation_coherence", "Orientation coherence"),
    ("junction_density", "Connectivity proxy (junctions)"),
    ("endpoint_density", "Connectivity proxy (endpoints)"),
    ("spacing_proxy_px", "Trabecular-spacing proxy"),
    ("texture_contrast", "GLCM contrast"),
    ("texture_correlation", "GLCM correlation"),
    ("texture_energy", "GLCM energy"),
    ("texture_homogeneity", "GLCM homogeneity"),
    ("lbp_uniform_ratio", "LBP uniform-pattern ratio"),
    ("entropy_bits", "Image entropy"),
    ("porosity_proxy_percent", "Porosity-related radiographic proxy"),
    ("quality_status", "Acceptable / Review required"),
]


def new_report_id():
    return "PFA-" + uuid.uuid4().hex[:12].upper()


def export_csv(rows_per_side, quality, out_path, image_id):
    """rows_per_side: {'Left': measurement_dict, 'Right': measurement_dict}."""
    report_id = new_report_id()
    with open(out_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([f for f, _ in CSV_FIELDS])
        for side in ("Left", "Right"):
            m = rows_per_side.get(side) or {}
            bbox = m.get("_bbox_xywh") or [None, None, None, None]
            row = {
                "report_id": report_id,
                "image_id": image_id,
                "side": side,
                "detection_confidence": m.get("_detection_confidence"),
                "roi_x": bbox[0], "roi_y": bbox[1],
                "roi_width": bbox[2], "roi_height": bbox[3],
                "mask_area_pixels": m.get("_mask_area_pixels"),
                "head_radius_pixels": m.get("femoral_head_radius_px"),
                "neck_width_pixels": m.get("femoral_neck_width_px"),
                "neck_shaft_angle_deg": m.get("neck_shaft_angle_deg"),
                "cortical_ratio": m.get("cortical_width_ratio"),
                "edge_density": m.get("edge_density"),
                "skeleton_density": m.get("skeleton_density"),
                "orientation_coherence": m.get("orientation_coherence"),
                "junction_density": m.get("junction_density"),
                "endpoint_density": m.get("endpoint_density"),
                "spacing_proxy_px": m.get("spacing_proxy_px"),
                "texture_contrast": m.get("glcm_contrast"),
                "texture_correlation": m.get("glcm_correlation"),
                "texture_energy": m.get("glcm_energy"),
                "texture_homogeneity": m.get("glcm_homogeneity"),
                "lbp_uniform_ratio": m.get("lbp_uniform_ratio"),
                "entropy_bits": m.get("entropy_bits"),
                "porosity_proxy_percent": m.get("porosity_proxy_percent"),
                "quality_status": quality.get("quality_status"),
            }
            writer.writerow([_fmt(row[f]) for f, _ in CSV_FIELDS])
    return report_id, out_path


def _fmt(value):
    if value is None:
        return ""                        # missing measurements stay EMPTY
    if isinstance(value, float):
        return "%.4f" % value
    return str(value)


# --------------------------------------------------------------------------
# PDF report
# --------------------------------------------------------------------------
def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleX", parent=styles["Title"], fontSize=15,
                              leading=19, spaceAfter=10))
    styles.add(ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=11,
                              leading=14, spaceBefore=10, spaceAfter=4,
                              textColor=colors.HexColor("#1F3B5C")))
    styles.add(ParagraphStyle("BodyX", parent=styles["BodyText"], fontSize=8.5,
                              leading=11.5))
    styles.add(ParagraphStyle("SmallX", parent=styles["BodyText"], fontSize=7.5,
                              leading=9.5, textColor=colors.HexColor("#555555")))
    return styles


def generate_pdf_report(out_path, image_id, quality, detections, seg_stats,
                        measurements, figures, warnings):
    """Build Femur_Analysis_Report.pdf (research report)."""
    report_id = new_report_id()
    styles = _styles()
    story = []

    story.append(Paragraph("Automated Proximal-Femur Image Analysis - "
                           "Research Report", styles["TitleX"]))
    meta = Table([
        ["Report ID", report_id, "Processing date",
         datetime.datetime.now().strftime("%Y-%m-%d %H:%M")],
        ["Image ID (anonymised)", image_id, "Software version",
         "v%s" % settings.SOFTWARE_VERSION],
        ["Quality status", quality.get("quality_status", "-"),
         "Sharpness (Laplacian var.)",
         "%.1f" % quality.get("sharpness_laplacian_var", float("nan"))],
        ["Mean intensity", "%.1f" % quality.get("mean_intensity", float("nan")),
         "Contrast (std)", "%.1f" % quality.get("contrast", float("nan"))],
    ], colWidths=[4.4 * cm, 5.2 * cm, 4.6 * cm, 3.8 * cm])
    meta.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C3D0")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EDF2F7")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EDF2F7")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story += [meta, Spacer(1, 8)]

    story.append(Paragraph("1. Localisation results", styles["H2X"]))
    det_rows = [["Side", "Status", "Confidence", "Source"]]
    for side in ("Left", "Right"):
        det = detections.get(side)
        if det is None:
            det_rows.append([side, "NOT DETECTED", "-", "-"])
        else:
            det_rows.append([side, "Detected", "%.3f" % det["confidence"],
                             det.get("source", "-")])
    story += [_table(det_rows), Spacer(1, 6)]

    story.append(Paragraph("2. Segmentation", styles["H2X"]))
    seg_rows = [["Side", "Mask area (px)", "Area fraction"]]
    for side in ("Left", "Right"):
        st = seg_stats.get(side) or {}
        seg_rows.append([side, _fmt(st.get("mask_area_pixels")),
                         _fmt(st.get("area_fraction"))])
    story += [_table(seg_rows), Spacer(1, 6)]

    story.append(Paragraph("3. Extracted ROI figures", styles["H2X"]))
    for side, fig_path in figures.items():
        if fig_path and os.path.exists(fig_path):
            img = ImageReader(fig_path)
            iw, ih = img.getSize()
            w = 8.2 * cm
            story += [Image(fig_path, width=w, height=w * ih / iw),
                      Paragraph("Figure: %s side ROI decomposition" % side,
                                styles["SmallX"]), Spacer(1, 4)]

    story.append(Paragraph("4. Structural measurements", styles["H2X"]))
    from classical.structural_analysis import MEASUREMENT_ROWS
    m_rows = [["Measurement", "Left", "Right", "Unit"]]
    for key, label, unit in MEASUREMENT_ROWS:
        m_rows.append([label,
                       _fmt(measurements["Left"].get(key)) if
                       measurements.get("Left") else "",
                       _fmt(measurements["Right"].get(key)) if
                       measurements.get("Right") else "",
                       unit])
    story += [_table(m_rows), Spacer(1, 6)]

    story.append(Paragraph("5. Side-to-side comparison", styles["H2X"]))
    story.append(Paragraph(
        "Left/right differences are computed only for measurements available "
        "on both sides. Values are in pixels or dimensionless ratios unless "
        "valid DICOM pixel spacing or a calibration marker is available.",
        styles["BodyX"]))

    if warnings:
        story.append(Paragraph("6. Warnings", styles["H2X"]))
        for w in warnings:
            story.append(Paragraph("- %s" % w, styles["BodyX"]))

    story += [Spacer(1, 10),
              Paragraph("Disclaimer", styles["H2X"]),
              Paragraph(settings.DISCLAIMER, styles["SmallX"])]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    SimpleDocTemplate(out_path, pagesize=A4,
                      topMargin=1.6 * cm, bottomMargin=1.6 * cm).build(story)
    return report_id, out_path


def _table(data, width=17.8 * cm):
    t = Table(data, colWidths=[width / len(data[0])] * len(data[0]))
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C3D0")),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3B5C")),
             ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("FONTSIZE", (0, 0), (-1, -1), 8),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1),
              [colors.white, colors.HexColor("#F5F8FB")])]
    t.setStyle(TableStyle(style))
    return t
