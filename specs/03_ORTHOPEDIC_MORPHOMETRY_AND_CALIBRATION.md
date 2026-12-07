# 03 — Orthopedic Morphometry, Physical Calibration & AI QA Specification

**Primary Module:** `D:\bone\medical_engine.py`

---

## 1. Anatomical Laterality Convention

All AP pelvic/hip radiographs follow standard radiological display convention:
- **Patient's Anatomical RIGHT (`Right`)** appears on the **IMAGE LEFT** ($x < 0.55 \cdot W$). Target classes: `[4: FemurR, 6: GreaterTrochanterR, 12: LesserTrochanterR, 2: AcetabulumR]`.
- **Patient's Anatomical LEFT (`Left`)** appears on the **IMAGE RIGHT** ($x > 0.45 \cdot W$). Target classes: `[3: FemurL, 5: GreaterTrochanterL, 11: LesserTrochanterL, 1: AcetabulumL]`.

---

## 2. Side-Specific Proximal Femur ROI Extraction (`extract_proximal_femur_rois`)

For each side (`Right`, `Left`):
1. **Hemilateral Masking**: Zeroes out pixels outside the side's expected horizontal range (`[0.0, 0.55]·W` for Right; `[0.45, 1.0]·W` for Left).
2. **Primary Component Isolation**: Runs 8-connected components, selects largest body (requires `area >= 0.002 * H * W`), and merges adjacent components with `area >= 0.04 * prim_area` within `bw + 60` px horizontally and `bh + 60` px vertically.
3. **Midline-Clamped Padding**: Expands bounding box by `padding_ratio = 0.15` (`15%`), clamped at `x1 <= 0.58 * W` (Right) and `x0 >= 0.42 * W` (Left) to avoid contralateral pelvic contamination.
4. **Colored Sub-Structure Overlay (`overlay_bgr`)**: Blends target structures at `60%` radiograph + `40%` `COLOR_PALETTE` color with `2px` green external contour (`(0, 255, 0)`).
5. **Morphometric Decomposition**: Invokes `compute_femur_orthopedic_morphometry` on the isolated femur complex.

---

## 3. Orthopedic Morphometry & CCD/NSA Angle (`compute_femur_orthopedic_morphometry`)

Given a proximal femur crop `(ch, cw)` and binary mask `sub_femur`:

### 3.1 Geometric Algorithms
1. **Cortical Contour**: Draws external contours in yellow `(0, 255, 255)` (`2px`).
2. **Medial Femoral Head Localization**:
   - Computes Euclidean distance transform `cv2.distanceTransform(binary, cv2.DIST_L2, 5)`.
   - Restricts search to superior medial quadrant (`y < 0.35 * ch`; `x < 0.55 * cw` for Patient Left; `x > 0.45 * cw` for Patient Right).
   - Maximum distance pixel gives center $(hx, hy)$ and radius $R_{\text{head}}$ (fallback: `hy=0.15*ch`, `r_head=40.0`).
3. **Longitudinal Diaphyseal Shaft Axis**:
   - Fits L2 line (`cv2.fitLine`) to bone pixels in the inferior shaft zone (`y >= 0.60 * ch`, requiring `>= 20` pixels).
   - Extracts downward-oriented unit vector $\vec{v}_{\text{shaft}} = (vx, vy)$ ($vy \ge 0$) and anchor $(x_0, y_0)$.
4. **Femoral Neck Axis & Narrowest Isthmus Caliper Sweep**:
   - Computes trochanteric junction anchor at $y = 0.32 \cdot ch$ along the shaft axis.
   - Defines unit neck vector $\vec{v}_{\text{neck}}$ from $(hx, hy)$ to trochanteric anchor and perpendicular unit vector $\vec{u}_{\perp}$.
   - Sweeps 24 evenly spaced cross-sections along $\vec{v}_{\text{neck}}$ from $\max(10, 0.7 \cdot R_{\text{head}})$ to $\max(20, 1.7 \cdot R_{\text{head}})$, sampling perpendicular chords of half-width $1.6 \cdot R_{\text{head}}$.
   - Records narrowest continuous chord $> 8\text{ px}$ as `neck_width_px` and its midpoint `neck_pt`.
5. **Neck-Shaft Angle (NSA / CCD Angle)**:
   $$\theta = \arccos\left(\operatorname{clip}(\vec{v}_{\text{neck}} \cdot \vec{v}_{\text{shaft}}, -1, 1)\right) \text{ (degrees)}$$
   $$\text{NSA} = \begin{cases} 180^\circ - \theta & \text{if } \theta < 90^\circ \\ \theta & \text{otherwise} \end{cases}$$
   - **Normal**: `120.0° <= NSA <= 135.0°`
   - **Coxa Vara**: `NSA < 120.0°`
   - **Coxa Valga**: `NSA > 135.0°`
6. **DEXA-Standard Rectangular Neck ROI Box**:
   - Width: $\text{box\_w} = \max(24.0, 1.12 \cdot W_{\text{neck}})$
   - Height: $\text{box\_h} = \max(28.0, 0.65 \cdot W_{\text{neck}})$
   - Centered at `neck_pt`, oriented along $(\vec{u}_{\perp}, \vec{v}_{\text{neck}})$, rendered in cyan `(255, 255, 0)`.

### 3.2 Visual Annotations on `annotated_bgr`
- Yellow external cortical contour
- Cyan femoral neck axis, diaphyseal shaft axis, rotated DEXA neck box, and trigonometric angle projection wedge
- White femoral head center dot and circumference circle
- In-situ labels:
  - `DEXA: <w_mm>x<h_mm>mm (<w_px>x<h_px>px)`
  - `Head: <d_mm>mm (<d_px>px)`
- Bottom high-contrast badge:
  - `NSA: <nsa>° (<status>) | Neck: <w_mm>mm (<w_cm>cm / <w_px>px)`

---

## 4. Physical Scale & Dual-Unit Calibration Specification

### 4.1 Pixel Spacing Resolution
| Preset Option | `pixel_spacing_mm` | Basis |
|---|---|---|
| Standard Digital X-Ray *(default)* | `0.175` mm/px | Typical AP pelvic digital flat-panel detector |
| High-Resolution Detector | `0.140` mm/px | High-density flat-panel detector |
| Computed Radiography (CR) | `0.200` mm/px | CR phosphor imaging plate |
| Anatomical Auto-Scale | `"auto"` | Calibrated per femur from detected head diameter: `46.0 / (2.0 * max(10.0, r_head))` |
| Custom Pixel Spacing | `0.080` – `0.350` mm/px | User slider (`step=0.005`) |

### 4.2 Unit Conversion Formulas (Dual Pixel + Metric Output)
- **Linear Dimension**: $\text{mm} = \text{px} \times s$, $\text{cm} = \text{mm} / 10.0$
- **Anatomical Area**: $\text{cm}^2 = \text{area\_px} \times (s / 10.0)^2$
- **All Returned Morphometry Keys**:
  `nsa_deg`, `nsa_status`, `head_center`, `head_radius_px/mm/cm`, `head_diameter_mm/cm`, `neck_width_px/mm/cm`, `dexa_box_w_px/mm/cm`, `dexa_box_h_px/mm/cm`, `pixel_spacing_mm`, `neck_center`, `cortical_ratio`, `annotated_bgr`.

---

## 5. Autonomous AI Quality Assurance (QA) Supervisor (`evaluate_ai_qa_supervisor`)

Audits every radiograph across **5 clinical checks**, producing `"VERIFIED"` if `0` flags or `"REVIEW_REQUIRED"` otherwise:

| # | Check Name | Pass Condition | Flag Condition |
|---:|---|---|---|
| 1 | **Bilateral Femoral Presence** | Both `FemurL` and `FemurR` present | Either femur missing |
| 2 | **Bilateral Symmetry Index** | `0.75 <= FemurL_area / FemurR_area <= 1.30` | Ratio outside `[0.75, 1.30]` or unilateral visibility |
| 3 | **Trochanteric Landmark Integrity** | `>= 2` of 4 trochanters (`Greater/Lesser Trochanter L/R`) detected | `< 2` trochanteric landmarks detected |
| 4 | **FOV Margin / Clipping Check** | Femur pixels (`classes 3, 4`) do not touch 3px border at left, right, or bottom | Femoral pixels touch image border |
| 5 | **Cortical Bone Mass Proportion** | `8.0% <= total_bone_pct <= 55.0%` | Coverage outside `[8.0%, 55.0%]` |
