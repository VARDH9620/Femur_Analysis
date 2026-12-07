#!/usr/bin/env python3
"""
Medical PDF Report Generator for Pelvic & Femur Radiograph Analysis.
Generates an official document summarizing:
1. Original X-Ray & Multi-class Anatomical Recognition Map
2. 3-Panel Triptych Bone Segmentation
3. Quantitative Anatomical Findings & Bilateral Symmetry Measurements
"""

import os
import tempfile
from datetime import datetime
from typing import Dict, Optional, Union

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.classes import CLASS_NAMES


def generate_pdf_report(
    output_pdf_path: str,
    image_id: str,
    orig_bgr: np.ndarray,
    color_map_bgr: np.ndarray,
    triptych_bgr: Optional[np.ndarray],
    class_stats: Dict[str, dict],
    total_bone_pct: float,
    model_name: str = "MONAI UNet 19-Class (RTX 3060)",
    qa_results: Optional[Dict] = None,
    femur_rois: Optional[Dict] = None,
    pixel_spacing_mm: Union[float, str] = 0.175,
    preprocessing_info: Optional[Dict] = None,
    confidence_info: Optional[Dict] = None,
    roi_measurements: Optional[Dict] = None,
    reviewer_decision: Optional[Dict] = None,
    include_advanced_nsa: bool = True,
    validation_summary: Optional[Dict] = None,
) -> str:
    """Generate a medical document report PDF."""
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    # Resolve physical scale factor
    if isinstance(pixel_spacing_mm, str) and pixel_spacing_mm.lower() == "auto":
        # Extract from femur_rois if auto-calibrated
        spacing = 0.175
        if femur_rois:
            for s in ["Right", "Left"]:
                sp = femur_rois.get(s, {}).get("pixel_spacing_mm")
                if sp and float(sp) > 0:
                    spacing = float(sp)
                    break
    else:
        try:
            spacing = float(pixel_spacing_mm) if float(pixel_spacing_mm) > 0 else 0.175
        except (ValueError, TypeError):
            spacing = 0.175

    # Custom styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1A365D"),
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=10,
        spaceAfter=4,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#2D3748"),
    )
    cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#1A202C"),
    )

    story = []

    # 1. Header
    story.append(Paragraph("PELVIC & PROXIMAL FEMUR RADIOGRAPH ANALYSIS", title_style))
    story.append(Paragraph("Deep Learning Bone Segmentation & Anatomical Landmark Recognition Report", subtitle_style))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceAfter=10))

    # 2. Meta Info Box
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        [
            Paragraph("<b>Study ID:</b> " + image_id, cell_style),
            Paragraph("<b>Date/Time:</b> " + date_str, cell_style),
        ],
        [
            Paragraph("<b>AI Engine:</b> " + model_name, cell_style),
            Paragraph(f"<b>Overall Bone Mass Ratio:</b> {total_bone_pct:.2f}%", cell_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[270, 270])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Temporary directory for image embedding
    temp_dir = tempfile.mkdtemp()

    # 3. Visuals Section
    story.append(Paragraph("1. VISUAL FINDINGS & SEGMENTATION MAPS", heading_style))

    # Save high-resolution images (preserving full fidelity up to 1600px with 98% quality)
    orig_path = os.path.join(temp_dir, "orig.jpg")
    color_path = os.path.join(temp_dir, "color.jpg")

    oh, ow = orig_bgr.shape[:2]
    max_dim = 1600
    if max(oh, ow) > max_dim:
        scale = max_dim / float(max(oh, ow))
        orig_save = cv2.resize(orig_bgr, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_AREA)
        color_save = cv2.resize(color_map_bgr, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_AREA)
    else:
        orig_save = orig_bgr
        color_save = color_map_bgr

    cv2.imwrite(orig_path, orig_save, [cv2.IMWRITE_JPEG_QUALITY, 98])
    cv2.imwrite(color_path, color_save, [cv2.IMWRITE_JPEG_QUALITY, 98])

    disp_w = 260
    disp_h = int(disp_w * (oh / ow))
    if disp_h > 260:
        disp_h = 260
        disp_w = int(disp_h * (ow / oh))

    img_table_data = [
        [
            Paragraph("<b>Original Radiograph (AP View)</b>", cell_bold),
            Paragraph("<b>18-Class Anatomical Recognition Map</b>", cell_bold),
        ],
        [
            RLImage(orig_path, width=disp_w, height=disp_h),
            RLImage(color_path, width=disp_w, height=disp_h),
        ],
    ]
    img_table = Table(img_table_data, colWidths=[270, 270])
    img_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 10))

    # Triptych panel if available (crisp high-resolution)
    if triptych_bgr is not None:
        trip_path = os.path.join(temp_dir, "triptych.jpg")
        th, tw = triptych_bgr.shape[:2]
        max_trip_w = 2400
        if tw > max_trip_w:
            trip_save = cv2.resize(triptych_bgr, (max_trip_w, int(th * (max_trip_w / tw))), interpolation=cv2.INTER_AREA)
        else:
            trip_save = triptych_bgr
        cv2.imwrite(trip_path, trip_save, [cv2.IMWRITE_JPEG_QUALITY, 98])

        disp_tw = 540
        disp_th = int(disp_tw * (th / tw))
        story.append(Paragraph("<b>3-Panel Solid Bone Triptych: [Original | Bone Mask | Green Overlay]</b>", cell_bold))
        story.append(Spacer(1, 3))
        story.append(RLImage(trip_path, width=disp_tw, height=disp_th))
        story.append(Spacer(1, 12))

    # 4. Quantitative Table (Physical Metrics & Pixels Dual Display)
    story.append(Paragraph(f"2. QUANTITATIVE ANATOMICAL STRUCTURE INVENTORY (Scale: {spacing:.3f} mm/px)", heading_style))

    headers = [
        Paragraph("<b>Structure Name</b>", cell_bold),
        Paragraph("<b>Status</b>", cell_bold),
        Paragraph("<b>Area (cm² / px)</b>", cell_bold),
        Paragraph("<b>Bone Mass %</b>", cell_bold),
        Paragraph("<b>Bounding Box (mm / px) [W × H]</b>", cell_bold),
    ]
    table_rows = [headers]

    for cname in CLASS_NAMES[1:]:
        info = class_stats.get(cname, {})
        present = info.get("present", False)
        status_text = "<font color='green'><b>Identified</b></font>" if present else "<font color='gray'>Not Visualized</font>"
        area_px = info.get('area', 0)
        area_cm2 = (area_px * (spacing / 10.0) ** 2) if present else 0.0
        area_val = f"{area_cm2:.2f} cm² ({area_px:,} px)" if present else "-"
        pct_val = f"{info.get('pct_of_bone', 0.0):.2f}%" if present else "-"
        
        # Parse bbox to mm and px
        bbox_str = str(info.get('bbox', '-'))
        if present and "[" in bbox_str:
            try:
                parts = [int(p.strip()) for p in bbox_str.strip("[]").split(",")]
                dim_w_mm = parts[2] * spacing
                dim_h_mm = parts[3] * spacing
                bbox_val = f"{dim_w_mm:.1f}×{dim_h_mm:.1f} mm ({parts[2]}×{parts[3]} px)"
            except Exception:
                bbox_val = bbox_str
        else:
            bbox_val = "-"

        table_rows.append([
            Paragraph(cname, cell_style),
            Paragraph(status_text, cell_style),
            Paragraph(area_val, cell_style),
            Paragraph(pct_val, cell_style),
            Paragraph(bbox_val, cell_style),
        ])

    quant_table = Table(table_rows, colWidths=[110, 85, 110, 75, 160])
    quant_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("PADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ]))
    story.append(quant_table)
    story.append(Spacer(1, 12))

    # 5. Bilateral Symmetry Index (Physical cm² & px)
    story.append(Paragraph("3. BILATERAL SYMMETRY ANALYSIS", heading_style))

    pairs = [
        ("Femur (Shaft/Head)", "FemurL", "FemurR"),
        ("Iliac Wing", "IliumL", "IliumR"),
        ("Acetabulum", "AcetabulumL", "AcetabulumR"),
        ("Pubic Bone", "PubisL", "PubisR"),
        ("Ischium", "IschiumL", "IschiumR"),
        ("Greater Trochanter", "GreaterTrochanterL", "GreaterTrochanterR"),
    ]

    sym_headers = [
        Paragraph("<b>Bilateral Feature</b>", cell_bold),
        Paragraph("<b>Left Area (cm² / px)</b>", cell_bold),
        Paragraph("<b>Right Area (cm² / px)</b>", cell_bold),
        Paragraph("<b>L/R Area Ratio</b>", cell_bold),
        Paragraph("<b>Symmetry Assessment</b>", cell_bold),
    ]
    sym_rows = [sym_headers]

    for feat, l_key, r_key in pairs:
        l_area_px = class_stats.get(l_key, {}).get("area", 0)
        r_area_px = class_stats.get(r_key, {}).get("area", 0)

        l_area_cm2 = l_area_px * (spacing / 10.0) ** 2
        r_area_cm2 = r_area_px * (spacing / 10.0) ** 2

        if l_area_px > 0 and r_area_px > 0:
            ratio = l_area_px / r_area_px
            status = "Symmetric (Balanced)" if 0.85 <= ratio <= 1.15 else "Asymmetric Variant"
            ratio_str = f"{ratio:.3f}"
        else:
            ratio_str = "N/A"
            status = "Incomplete Visibility"

        sym_rows.append([
            Paragraph(feat, cell_style),
            Paragraph(f"{l_area_cm2:.2f} cm² ({l_area_px:,} px)" if l_area_px > 0 else "-", cell_style),
            Paragraph(f"{r_area_cm2:.2f} cm² ({r_area_px:,} px)" if r_area_px > 0 else "-", cell_style),
            Paragraph(ratio_str, cell_style),
            Paragraph(status, cell_style),
        ])

    sym_table = Table(sym_rows, colWidths=[130, 110, 110, 80, 110])
    sym_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("PADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ]))
    story.append(sym_table)
    story.append(Spacer(1, 14))

    # 4. Optional AI QA Supervisor Checklist
    if qa_results is not None:
        story.append(Paragraph("4. AI QUALITY ASSURANCE (QA) SUPERVISOR AUDIT", heading_style))
        qa_status_color = "#2E7D32" if qa_results.get("status") == "VERIFIED" else "#D97706"
        qa_banner_text = f"<b>Verification Status:</b> <font color='{qa_status_color}'><b>{qa_results.get('verdict_title', 'AUDIT COMPLETE')}</b></font> ({qa_results.get('passed_count', 0)}/{qa_results.get('total_checks', 5)} Checks Passed)"
        story.append(Paragraph(qa_banner_text, cell_style))
        story.append(Spacer(1, 6))

        qa_rows = [[
            Paragraph("<b>Diagnostic Integrity Check</b>", cell_bold),
            Paragraph("<b>Status</b>", cell_bold),
            Paragraph("<b>Clinical Verification Finding</b>", cell_bold)
        ]]
        for chk in qa_results.get("checklist", []):
            st_color = "#2E7D32" if chk.get("status") == "PASS" else "#D97706"
            qa_rows.append([
                Paragraph(chk.get("name", ""), cell_style),
                Paragraph(f"<font color='{st_color}'><b>{chk.get('status', '')}</b></font>", cell_style),
                Paragraph(chk.get("detail", ""), cell_style),
            ])
        qa_table = Table(qa_rows, colWidths=[150, 70, 320])
        qa_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("PADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ]))
        story.append(qa_table)
        story.append(Spacer(1, 14))

    # 5. Optional Bilateral Proximal Femur ROIs (Anatomical & Orthopedic Dual-View)
    if femur_rois is not None and (femur_rois.get("Left", {}).get("present") or femur_rois.get("Right", {}).get("present")):
        story.append(Paragraph("5. STANDARDIZED BILATERAL PROXIMAL FEMUR ANALYSIS & ORTHOPEDIC MORPHOMETRY", heading_style))
        story.append(Spacer(1, 4))
        
        # We present: Row 1 = Color-Coded Anatomical Sub-Structures, Row 2 = Orthopedic Morphometry & CCD Calculations
        roi_table_rows = []
        
        # Headers
        roi_table_rows.append([
            Paragraph("<b>Patient Right Femur (Anatomical Sub-Structures)</b>", cell_bold),
            Paragraph("<b>Patient Left Femur (Anatomical Sub-Structures)</b>", cell_bold)
        ])
        
        anat_cells = []
        for side in ["Right", "Left"]:
            r_info = femur_rois.get(side, {})
            anat_img = r_info.get("overlay_bgr")
            if r_info.get("present") and anat_img is not None:
                tmp_anat = os.path.join(temp_dir, f"roi_anat_{side}.png")
                cv2.imwrite(tmp_anat, anat_img)
                ah, aw = anat_img.shape[:2]
                disp_w = 2.4 * inch
                disp_h = disp_w * (ah / float(aw))
                if disp_h > 2.6 * inch:
                    disp_h = 2.6 * inch
                    disp_w = disp_h * (float(aw) / ah)
                anat_cells.append(RLImage(tmp_anat, width=disp_w, height=disp_h))
            else:
                anat_cells.append(Paragraph(f"<i>{side} Femur Anatomical ROI Not Visualized</i>", cell_style))
        roi_table_rows.append(anat_cells)

        # Captions for Anatomical Views
        anat_caps = []
        for side in ["Right", "Left"]:
            r_info = femur_rois.get(side, {})
            if r_info.get("present"):
                w_px = r_info.get('width_px', 0)
                h_px = r_info.get('height_px', 0)
                w_mm = w_px * spacing
                h_mm = h_px * spacing
                w_cm = w_mm / 10.0
                h_cm = h_mm / 10.0
                anat_caps.append(Paragraph(
                    f"<b>{side} Femur Field:</b> <b>{w_mm:.1f} × {h_mm:.1f} mm</b> ({w_cm:.1f} × {h_cm:.1f} cm | {w_px} × {h_px} px)<br/>"
                    f"<font color='#0284C7'>■</font> Shaft/Head &nbsp;<font color='#16A34A'>■</font> Greater Tr. &nbsp;<font color='#9333EA'>■</font> Lesser Tr.",
                    cell_style
                ))
            else:
                anat_caps.append(Paragraph("", cell_style))
        roi_table_rows.append(anat_caps)

        # Row 2: Orthopedic Morphometry & NSA Angle (Owner-Unlocked Only)
        if include_advanced_nsa:
            roi_table_rows.append([
                Paragraph("<b>Patient Right Femur (Orthopedic CCD Angle & DEXA Box)</b>", cell_bold),
                Paragraph("<b>Patient Left Femur (Orthopedic CCD Angle & DEXA Box)</b>", cell_bold)
            ])

            morph_cells = []
            for side in ["Right", "Left"]:
                r_info = femur_rois.get(side, {})
                morph_img = r_info.get("morphometry_overlay_bgr")
                if r_info.get("present") and morph_img is not None:
                    tmp_morph = os.path.join(temp_dir, f"roi_morph_{side}.png")
                    cv2.imwrite(tmp_morph, morph_img)
                    mh, mw = morph_img.shape[:2]
                    disp_w = 2.4 * inch
                    disp_h = disp_w * (mh / float(mw))
                    if disp_h > 2.6 * inch:
                        disp_h = 2.6 * inch
                        disp_w = disp_h * (float(mw) / mh)
                    morph_cells.append(RLImage(tmp_morph, width=disp_w, height=disp_h))
                else:
                    morph_cells.append(Paragraph(f"<i>{side} Femur Morphometry Not Visualized</i>", cell_style))
            roi_table_rows.append(morph_cells)

            morph_caps = []
            for side in ["Right", "Left"]:
                r_info = femur_rois.get(side, {})
                if r_info.get("present") and r_info.get("nsa_deg") is not None:
                    nsa_val = r_info.get("nsa_deg", 0)
                    nsa_st = r_info.get("nsa_status", "N/A")
                    neck_w_px = r_info.get("neck_width_px", 0)
                    neck_w_mm = r_info.get("neck_width_mm") or (neck_w_px * spacing)
                    neck_w_cm = neck_w_mm / 10.0

                    head_r_px = r_info.get("head_radius_px", 0)
                    head_d_px = int(head_r_px * 2)
                    head_d_mm = r_info.get("head_diameter_mm") or (head_d_px * spacing)
                    head_d_cm = head_d_mm / 10.0
                    head_r_mm = head_d_mm / 2.0
                    head_r_cm = head_r_mm / 10.0

                    box_w_px = int(r_info.get("dexa_box_w_px", neck_w_px * 1.12))
                    box_h_px = int(r_info.get("dexa_box_h_px", neck_w_px * 0.65))
                    box_w_mm = r_info.get("dexa_box_w_mm") or (box_w_px * spacing)
                    box_h_mm = r_info.get("dexa_box_h_mm") or (box_h_px * spacing)
                    box_w_cm = box_w_mm / 10.0
                    box_h_cm = box_h_mm / 10.0

                    cwr = r_info.get("cortical_ratio", 0.82)
                    box_str = f"<br/>DEXA ROI Box: <b>{box_w_mm:.1f} × {box_h_mm:.1f} mm</b> ({box_w_cm:.2f} × {box_h_cm:.2f} cm | {box_w_px} × {box_h_px} px)"

                    morph_caps.append(Paragraph(
                        f"<b>NSA (CCD Angle, Research-Only): {nsa_val:.1f}°</b> [{nsa_st}]<br/>"
                        f"Minimal Neck Width: <b>{neck_w_mm:.1f} mm</b> ({neck_w_cm:.2f} cm | {int(neck_w_px)} px) | CWR: <b>{cwr:.2f}</b><br/>"
                        f"Femoral Head Ø: <b>{head_d_mm:.1f} mm</b> ({head_d_cm:.2f} cm | {head_d_px} px) [R: {head_r_mm:.1f} mm / {head_r_cm:.2f} cm / {int(head_r_px)} px]{box_str}",
                        cell_style
                    ))
                else:
                    morph_caps.append(Paragraph("", cell_style))
            roi_table_rows.append(morph_caps)

        tbl_styles = [
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]
        if include_advanced_nsa:
            tbl_styles.append(("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#F1F5F9")))
        roi_table = Table(roi_table_rows, colWidths=[270, 270])
        roi_table.setStyle(TableStyle(tbl_styles))
        story.append(roi_table)
        story.append(Spacer(1, 14))

    # 6. Extended Objective 1-4 Summary (Basic Morphometry, Confidence, Quality & Reviewer Decision)
    if roi_measurements is not None or confidence_info is not None or preprocessing_info is not None or reviewer_decision is not None:
        story.append(Paragraph("6. PROXIMAL FEMUR BASIC MEASUREMENTS, CONFIDENCE & REVIEW", heading_style))

        if roi_measurements is not None:
            bm_rows = [[
                Paragraph("<b>Side / Metric</b>", cell_bold),
                Paragraph("<b>Head Ø (mm / px)</b>", cell_bold),
                Paragraph("<b>Min Neck W (mm / px)</b>", cell_bold),
                Paragraph("<b>Area (cm² / px)</b>", cell_bold),
                Paragraph("<b>Perimeter (mm / px)</b>", cell_bold),
                Paragraph("<b>Seg. Conf.</b>", cell_bold),
            ]]
            for side in ["Right", "Left"]:
                s_m = roi_measurements.get(side, {})
                c_m = (confidence_info or {}).get(side, {})
                conf_str = f"{c_m.get('confidence', 0.0):.2f} (<0.6: {c_m.get('low_conf_fraction', 1.0)*100:.1f}%)" if confidence_info else "-"
                if s_m.get("present"):
                    bm_rows.append([
                        Paragraph(f"Patient {side}", cell_bold),
                        Paragraph(f"{s_m.get('head_diameter_mm', 0):.1f} mm ({s_m.get('head_diameter_px', 0):.0f} px)", cell_style),
                        Paragraph(f"{s_m.get('neck_width_mm', 0):.1f} mm ({s_m.get('neck_width_px', 0):.0f} px)", cell_style),
                        Paragraph(f"{s_m.get('femoral_area_cm2', 0):.2f} cm² ({s_m.get('femoral_area_px', 0):,} px)", cell_style),
                        Paragraph(f"{s_m.get('femoral_perimeter_mm', 0):.1f} mm ({s_m.get('femoral_perimeter_px', 0):.0f} px)", cell_style),
                        Paragraph(conf_str, cell_style),
                    ])
                else:
                    bm_rows.append([
                        Paragraph(f"Patient {side}", cell_bold),
                        Paragraph("Not detected", cell_style),
                        Paragraph("-", cell_style),
                        Paragraph("-", cell_style),
                        Paragraph("-", cell_style),
                        Paragraph(conf_str, cell_style),
                    ])
            bm_table = Table(bm_rows, colWidths=[75, 95, 95, 100, 95, 80])
            bm_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("PADDING", (0, 0), (-1, -1), 3),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ]))
            story.append(bm_table)
            story.append(Spacer(1, 8))

        if preprocessing_info is not None:
            q_info = preprocessing_info.get("quality", {})
            q_warns = q_info.get("warnings", [])
            imp_flag = preprocessing_info.get("implant_suspected", False)
            imp_pct = preprocessing_info.get("implant_area_pct", 0.0)
            prep_lines = [
                f"<b>Quality Gate:</b> {q_info.get('overall_status', 'N/A')} | "
                f"Sharpness (Laplacian var): {q_info.get('sharpness_laplacian_var', 0):.1f} | "
                f"Contrast (std): {q_info.get('contrast_std', 0):.1f} | "
                f"Over/Underexposure: {q_info.get('overexposure_pct', 0):.1f}% / {q_info.get('underexposure_pct', 0):.1f}%",
                f"<b>Artefacts:</b> Markers masked={preprocessing_info.get('markers_detected', 0)} | "
                f"Border cropped={preprocessing_info.get('border_cropped', False)} | "
                f"Implant suspected={'YES' if imp_flag else 'No'} ({imp_pct:.2f}% bone area)",
            ]
            if q_warns:
                prep_lines.append("<b>Warnings:</b> " + "; ".join(q_warns))
            story.append(Paragraph("<br/>".join(prep_lines), cell_style))
            story.append(Spacer(1, 6))

        if reviewer_decision is not None:
            story.append(Paragraph(
                f"<b>Human Reviewer Decision:</b> {reviewer_decision.get('decision', 'Needs review')} "
                f"(Reviewer: {reviewer_decision.get('reviewer', 'N/A')})<br/>"
                f"<b>Reviewer Notes:</b> {reviewer_decision.get('comment', '') or 'None'}",
                cell_style,
            ))
            story.append(Spacer(1, 10))

    # 7. Optional Held-Out Test Set Validation Summary (model-level, NOT per-image score)
    if validation_summary is not None and validation_summary.get("aggregates"):
        aggs = validation_summary["aggregates"]
        v_cfg = validation_summary.get("config", {})
        story.append(Paragraph("7. VALIDATION (HELD-OUT TEST SET BENCHMARK — MODEL LEVEL)", heading_style))
        story.append(Paragraph(
            f"<i>Note: These are aggregate model-level metrics on the held-out "
            f"<b>{v_cfg.get('split', 'test')}</b> cohort (n={v_cfg.get('n_images', 'N/A')}), "
            f"not a ground-truth accuracy score for this individual radiograph.</i>",
            cell_style,
        ))
        story.append(Spacer(1, 4))

        def _fmt_agg(key: str) -> str:
            a = aggs.get(key) or {}
            if a.get("mean") is None:
                return "-"
            return f"{a['mean']:.4f} ± {a.get('std', 0.0):.4f} (CI95: [{a.get('ci95_low', 0.0):.4f}, {a.get('ci95_high', 0.0):.4f}])"

        val_rows = [
            [Paragraph("<b>Benchmark Metric</b>", cell_bold), Paragraph("<b>Held-Out Test Score (Mean ± Std)</b>", cell_bold)],
            [Paragraph("Binary U-Net Bone Dice (vs gtmask)", cell_style), Paragraph(_fmt_agg("unet_binary_dice"), cell_style)],
            [Paragraph("19-Class Solid Bone Dice (excl. class 13)", cell_style), Paragraph(_fmt_agg("unet_solid_bone_dice"), cell_style)],
            [Paragraph("19-Class Per-Structure Mean Dice", cell_style), Paragraph(_fmt_agg("multi_mean_dice"), cell_style)],
            [Paragraph("Classical Otsu Baseline Dice", cell_style), Paragraph(_fmt_agg("baseline_dice"), cell_style)],
        ]
        val_table = Table(val_rows, colWidths=[240, 300])
        val_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("PADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(val_table)
        story.append(Spacer(1, 10))

    # Disclaimer
    disclaimer = (
        "<b>RESEARCH PROTOTYPE DISCLAIMER:</b> This automated computer-aided visualization "
        "and morphometry report is generated for research and educational investigation only. "
        "It does NOT perform osteoporosis diagnosis, BMD estimation, or T-score classification. "
        "Measurements are computed directly from digital pixel data and do not replace formal "
        "radiological evaluation by a licensed radiologist or orthopedic specialist."
    )
    story.append(Paragraph(disclaimer, ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7,
        leading=9,
        textColor=colors.HexColor("#718096"),
    )))

    # Build PDF
    doc.build(story)
    return output_pdf_path
