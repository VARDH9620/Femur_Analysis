#!/usr/bin/env python3
"""
Medical PDF Report Generator for Pelvic & Femur Radiograph Analysis.
Generates an official document summarizing:
1. Original X-Ray & Multi-class Anatomical Recognition Map
2. 3-Panel Triptych Bone Segmentation
3. Quantitative Anatomical Findings & Bilateral Symmetry Measurements
"""

import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

CLASS_NAMES = [
    "Background",
    "AcetabulumL", "AcetabulumR",
    "FemurL", "FemurR",
    "GreaterTrochanterL", "GreaterTrochanterR",
    "IliumL", "IliumR",
    "IschiumL", "IschiumR",
    "LesserTrochanterL", "LesserTrochanterR",
    "PelvicBrim",
    "PubisL", "PubisR",
    "Sacrum-Coccyx",
    "TearDropL", "TearDropR"
]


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

    # Save resized images to temp
    orig_path = os.path.join(temp_dir, "orig.jpg")
    color_path = os.path.join(temp_dir, "color.jpg")
    cv2.imwrite(orig_path, cv2.resize(orig_bgr, (260, 260)))
    cv2.imwrite(color_path, cv2.resize(color_map_bgr, (260, 260)))

    img_table_data = [
        [
            Paragraph("<b>Original Radiograph (AP View)</b>", cell_bold),
            Paragraph("<b>18-Class Anatomical Recognition Map</b>", cell_bold),
        ],
        [
            RLImage(orig_path, width=260, height=260),
            RLImage(color_path, width=260, height=260),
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

    # Triptych panel if available
    if triptych_bgr is not None:
        trip_path = os.path.join(temp_dir, "triptych.jpg")
        cv2.imwrite(trip_path, cv2.resize(triptych_bgr, (540, 180)))
        story.append(Paragraph("<b>3-Panel Solid Bone Triptych: [Original | Bone Mask | Green Overlay]</b>", cell_bold))
        story.append(Spacer(1, 3))
        story.append(RLImage(trip_path, width=540, height=180))
        story.append(Spacer(1, 12))

    # 4. Quantitative Table
    story.append(Paragraph("2. QUANTITATIVE ANATOMICAL STRUCTURE INVENTORY", heading_style))

    headers = [
        Paragraph("<b>Structure Name</b>", cell_bold),
        Paragraph("<b>Status</b>", cell_bold),
        Paragraph("<b>Area (px)</b>", cell_bold),
        Paragraph("<b>Bone Mass %</b>", cell_bold),
        Paragraph("<b>Bounding Box (X, Y, W, H)</b>", cell_bold),
    ]
    table_rows = [headers]

    for cname in CLASS_NAMES[1:]:
        info = class_stats.get(cname, {})
        present = info.get("present", False)
        status_text = "<font color='green'><b>Identified</b></font>" if present else "<font color='gray'>Not Visualized</font>"
        area_val = f"{info.get('area', 0):,}" if present else "-"
        pct_val = f"{info.get('pct_of_bone', 0.0):.2f}%" if present else "-"
        bbox_val = f"{info.get('bbox', '-')}" if present else "-"

        table_rows.append([
            Paragraph(cname, cell_style),
            Paragraph(status_text, cell_style),
            Paragraph(area_val, cell_style),
            Paragraph(pct_val, cell_style),
            Paragraph(str(bbox_val), cell_style),
        ])

    quant_table = Table(table_rows, colWidths=[120, 90, 80, 80, 170])
    quant_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("PADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ]))
    story.append(quant_table)
    story.append(Spacer(1, 12))

    # 5. Bilateral Symmetry Index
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
        Paragraph("<b>Left Area (px)</b>", cell_bold),
        Paragraph("<b>Right Area (px)</b>", cell_bold),
        Paragraph("<b>L/R Area Ratio</b>", cell_bold),
        Paragraph("<b>Symmetry Assessment</b>", cell_bold),
    ]
    sym_rows = [sym_headers]

    for feat, l_key, r_key in pairs:
        l_area = class_stats.get(l_key, {}).get("area", 0)
        r_area = class_stats.get(r_key, {}).get("area", 0)

        if l_area > 0 and r_area > 0:
            ratio = l_area / r_area
            status = "Symmetric (Balanced)" if 0.85 <= ratio <= 1.15 else "Asymmetric Variant"
            ratio_str = f"{ratio:.3f}"
        else:
            ratio_str = "N/A"
            status = "Incomplete Visibility"

        sym_rows.append([
            Paragraph(feat, cell_style),
            Paragraph(f"{l_area:,}" if l_area > 0 else "-", cell_style),
            Paragraph(f"{r_area:,}" if r_area > 0 else "-", cell_style),
            Paragraph(ratio_str, cell_style),
            Paragraph(status, cell_style),
        ])

    sym_table = Table(sym_rows, colWidths=[140, 100, 100, 90, 110])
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

    # 5. Optional Bilateral Proximal Femur ROIs
    if femur_rois is not None and (femur_rois.get("Left", {}).get("present") or femur_rois.get("Right", {}).get("present")):
        story.append(Paragraph("5. STANDARDIZED PROXIMAL FEMUR REGIONS OF INTEREST (ROIs)", heading_style))
        roi_cells = []
        for side in ["Left", "Right"]:
            r_info = femur_rois.get(side, {})
            img_data = r_info.get("morphometry_overlay_bgr", r_info.get("overlay_bgr"))
            if r_info.get("present") and img_data is not None:
                tmp_roi = os.path.join(temp_dir, f"roi_{side}.jpg")
                cv2.imwrite(tmp_roi, img_data)
                img_flow = RLImage(tmp_roi, width=2.8 * inch, height=2.2 * inch)
                nsa_str = f"NSA: <b>{r_info.get('nsa_deg', 0):.1f}°</b> ({r_info.get('nsa_status', 'N/A')})" if r_info.get('nsa_deg') is not None else ""
                cap = Paragraph(f"<b>{side} Femur Orthopedic Morphometry</b><br/>{nsa_str}<br/>Dimensions: {r_info.get('width_px')}×{r_info.get('height_px')} px | Neck: {r_info.get('neck_width_px', 0):.0f} px", cell_style)
                roi_cells.append([img_flow, cap])
            else:
                roi_cells.append([Paragraph(f"<i>{side} Femur ROI Not Visualized</i>", cell_style)])

        # 2-column ROI table
        roi_table_data = [
            [roi_cells[0][0], roi_cells[1][0] if len(roi_cells) > 1 else ""],
            [roi_cells[0][1] if len(roi_cells[0]) > 1 else "", roi_cells[1][1] if len(roi_cells) > 1 and len(roi_cells[1]) > 1 else ""]
        ]
        roi_table = Table(roi_table_data, colWidths=[270, 270])
        roi_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(roi_table)
        story.append(Spacer(1, 14))

    # Disclaimer
    disclaimer = (
        "<b>RESEARCH PROTOTYPE DISCLAIMER:</b> This automated computer-aided detection "
        "report is generated for research and educational investigation only. Measurements "
        "are computed directly from digital pixel data. This report does not replace formal "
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
