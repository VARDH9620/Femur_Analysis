"""
Synthetic AP-pelvis phantom generator with ground truth.

PURPOSE AND HONEST SCOPE
------------------------
This generator produces SIMULATED radiograph-like images used to exercise
and evaluate the full pipeline end-to-end without any clinical data. The
phantoms are NOT real radiographs: anatomy is deliberately simplified and
statistics are synthetic. All quantitative results obtained on them are
demonstration/verification results of the software, not clinical evidence.

Anatomy per side (patient-anatomical convention, standard radiological
display: patient RIGHT on image-left, patient LEFT on image-right):
  femoral head   : ellipse (rx=rh, ry=1.05*rh)
  femoral neck   : capsule from head centre along the neck axis, width Wn
  greater/lesser trochanter : bulge ellipses at the neck base
  proximal shaft : vertical rounded rectangle, width ~1.6*Wn
Rendered with a bright cortical rim, a textured trabecular interior,
soft-tissue background, low-frequency illumination drift, Gaussian noise
and L/R side markers.

Ground truth per side: head equivalent radius sqrt(rx*ry), neck width,
neck-shaft angle, femur bounding box and the exact binary mask.
"""

import json
import os

import cv2
import numpy as np

from classical import settings

IMG_SIZE = settings.TARGET_SIZE  # (1024, 1024)


# --------------------------------------------------------------------------
# Shape helpers
# --------------------------------------------------------------------------
def _ellipse_mask(shape, center, rx, ry, angle_deg=0.0):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(round(center[0])), int(round(center[1]))),
                (int(round(rx)), int(round(ry))), angle_deg, 0, 360, 1, -1)
    return m


def _capsule_mask(shape, p0, p1, width):
    m = np.zeros(shape, np.uint8)
    p0 = (int(round(p0[0])), int(round(p0[1])))
    p1 = (int(round(p1[0])), int(round(p1[1])))
    cv2.line(m, p0, p1, 1, int(round(width)))
    cv2.circle(m, p0, int(round(width / 2.0)), 1, -1)
    cv2.circle(m, p1, int(round(width / 2.0)), 1, -1)
    return m


def _rect_mask(shape, x0, y0, w, h, radius):
    m = np.zeros(shape, np.uint8)
    x0, y0, w, h = int(x0), int(y0), int(w), int(h)
    m = cv2.rectangle(m, (x0, y0), (x0 + w, y0 + h), 1, -1)
    if radius > 0:
        m = cv2.erode(m, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(radius * 2), int(radius * 2))))
        m = cv2.dilate(m, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(radius * 2), int(radius * 2))))
    return m


# --------------------------------------------------------------------------
# One femur with ground truth
# --------------------------------------------------------------------------
def build_femur(shape, head_center, rh, neck_width, nsa_deg, side,
                shaft_length=270):
    """Build masks for one proximal femur.

    Returns (bone_mask, params_dict). `side` is the patient-anatomical
    side and determines the neck direction (medial head, lateral shaft).
    """
    H, W = shape
    neck_len = 2.15 * rh
    beta = np.radians(nsa_deg - 90.0)     # neck axis angle below horizontal
    if side == "Right":                   # patient right: femur on image-left,
        lateral = -1.0                    # head medial (towards image centre)
    else:
        lateral = +1.0
    u = np.array([lateral * np.cos(beta), np.sin(beta)])   # head -> shaft base
    u /= np.linalg.norm(u)
    v = np.array([0.0, 1.0])                              # shaft direction

    hx, hy = head_center
    junction = np.array([hx, hy]) + u * neck_len

    head = _ellipse_mask(shape, head_center, rh, 1.05 * rh)
    neck = _capsule_mask(shape, head_center, junction, neck_width)
    # greater trochanter: bulge on the lateral side just below the junction
    # (kept clearly less inscribed than the femoral head, as in real anatomy)
    troch_center = junction + v * (0.22 * neck_width)
    troch = _ellipse_mask(shape, troch_center, 1.05 * neck_width,
                          1.30 * neck_width)
    # lesser trochanter: small medial bulge slightly distal
    lesser_center = junction + v * (0.75 * neck_width) - \
        u * 0.55 * neck_width + np.array([-lateral * 0.5 * neck_width, 0])
    lesser = _ellipse_mask(shape, lesser_center, 0.42 * neck_width,
                           0.60 * neck_width)
    shaft = _rect_mask(shape, junction[0] - 0.80 * neck_width,
                       junction[1] + 0.30 * neck_width,
                       1.60 * neck_width, shaft_length, 8)

    bone = cv2.bitwise_or(head, neck)
    bone = cv2.bitwise_or(bone, troch)
    bone = cv2.bitwise_or(bone, lesser)
    bone = cv2.bitwise_or(bone, shaft)

    params = {
        "head_center": [float(hx), float(hy)],
        "rh_px": float(rh),
        "head_radius_eq_px": float(np.sqrt(rh * 1.05 * rh)),  # sqrt(rx*ry)
        "neck_width_px": float(neck_width),
        "neck_shaft_angle_deg": float(nsa_deg),
        "neck_axis_unit": [float(v) for v in u],
        "junction": [float(junction[0]), float(junction[1])],
    }
    return bone.astype(np.uint8), params


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render_phantom(rng, img_size=IMG_SIZE):
    """Render one synthetic AP-pelvis phantom + ground truth."""
    W, H = img_size
    base = 55.0 + 18.0 * np.sin(np.linspace(0, np.pi, H))[:, None] \
        + 8.0 * rng.standard_normal((H, W))

    # low-frequency illumination drift
    drift = cv2.GaussianBlur(
        rng.normal(0, 10, (H // 16, W // 16)).astype(np.float32), (5, 5), 0)
    drift = cv2.resize(drift, (W, H))
    base += drift
    base = np.clip(base, 30, 90).astype(np.float32)

    bone_layer = np.zeros((H, W), np.uint8)
    femur_all = np.zeros((H, W), np.uint8)
    gt = {"image": "phantom", "size": [W, H],
          "laterality_convention": settings.LATERALITY_CONVENTION,
          "sides": {}}

    pelvis = np.zeros((H, W), np.uint8)
    femur_masks = {}
    for side, x_sign in (("Right", -1), ("Left", +1)):
        cx = W // 2 + x_sign * int(W * rng.uniform(0.235, 0.275))
        cy = int(H * rng.uniform(0.30, 0.345))
        rh = float(rng.uniform(38, 48))
        neck_w = float(rng.uniform(28, 38))
        nsa = float(rng.uniform(118, 142))

        femur_mask, params = build_femur((H, W), (float(cx), float(cy)),
                                         rh, neck_w, nsa, side)
        params["side"] = side
        ys, xs = np.nonzero(femur_mask)
        params["bbox_xywh"] = [int(xs.min()), int(ys.min()),
                               int(xs.max() - xs.min() + 1),
                               int(ys.max() - ys.min() + 1)]
        # trabecular frequency differs slightly per side (asymmetry is
        # intentional so L/R comparison shows real variation)
        params["trab_freq_px"] = float(rng.uniform(4.5, 8.5) *
                                       (1.06 if side == "Left" else 0.94))
        gt["sides"][side] = params
        bone_layer |= femur_mask
        femur_all |= femur_mask
        femur_masks[side] = femur_mask

        # iliac wing: large wing above the hip; the acetabular notch and
        # the joint space are produced by the safety cut below
        ilium = _ellipse_mask((H, W), (cx - x_sign * 0.30 * rh,
                                       cy - 2.7 * rh),
                              2.1 * rh, 2.7 * rh, x_sign * -14)
        pelvis |= ilium

    # sacrum between the hips
    sacrum = _ellipse_mask((H, W), (W // 2, int(H * 0.16)),
                           int(W * 0.075), int(H * 0.14))
    pelvis |= sacrum

    # joint space: cut a ring around each head AND guarantee a >= 6 px
    # separation between every femur pixel and the pelvis so that the two
    # sides (and the pelvis) are always distinct connected components,
    # mirroring the radiolucent joint space of a real AP radiograph.
    gap = np.zeros((H, W), np.uint8)
    for side in ("Right", "Left"):
        p = gt["sides"][side]
        cx, cy = p["head_center"]
        cv2.circle(gap, (int(cx), int(cy)),
                   int(round(p["head_radius_eq_px"] * 1.38)), 1, -1)
    safety = cv2.dilate(femur_all, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (25, 25)))   # 12 px joint-space clearance
    pelvis = (pelvis & ~gap & ~safety).astype(np.uint8)

    bone_layer |= pelvis

    # ---------------- render intensities -------------------------------
    image = base.copy()
    cortex_all = cv2.erode(bone_layer, np.ones((3, 3), np.uint8))
    femur_inner_all = np.zeros((H, W), np.uint8)

    image[bone_layer > 0] = 205.0
    image[cortex_all > 0] = 205.0

    # trabecular texture inside EACH femur only (striations along its own
    # neck axis); the pelvis is rendered as compact bone
    tex = np.zeros((H, W), np.float32)
    for side in ("Right", "Left"):
        p = gt["sides"][side]
        inner = cv2.erode(femur_masks[side], np.ones((7, 7), np.uint8))
        femur_inner_all |= inner
        image[inner > 0] = 176.0
        yy, xx = np.nonzero(inner)
        u = np.array(p["neck_axis_unit"])
        proj = (xx - p["head_center"][0]) * u[0] + \
               (yy - p["head_center"][1]) * u[1]
        pattern = 22.0 * np.sin(2.0 * np.pi * proj / p["trab_freq_px"]) \
            + 8.0 * rng.standard_normal(proj.shape)
        tex[yy, xx] = pattern
    image += tex

    # cortical rim slightly brighter (cortex outside the trabecular cores)
    image[(cortex_all > 0) & (femur_inner_all == 0)] = 215.0

    # soft-tissue attenuation over bone (2-D projection look)
    image = 0.88 * image + 0.12 * base
    image = cv2.GaussianBlur(image, (3, 3), 1.0)
    image += rng.normal(0, 6.0, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)

    # L / R side markers (patient side; standard display)
    l_col = W - int(W * 0.06)
    r_col = int(W * 0.06)
    image = cv2.putText(image, "L", (l_col, int(H * 0.07)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, 235, 5)
    image = cv2.putText(image, "R", (r_col, int(H * 0.07)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, 235, 5)

    return image, bone_layer, gt


def generate_dataset(out_dir, n_images=12, seed=42, img_size=IMG_SIZE):
    """Generate the synthetic demo dataset (images + GT masks + GT json)."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = []
    for i in range(n_images):
        image, bone_mask, gt = render_phantom(rng, img_size)
        stem = "phantom_%03d" % i
        cv2.imwrite(os.path.join(out_dir, stem + ".png"), image)
        cv2.imwrite(os.path.join(out_dir, stem + "_gtmask.png"),
                    bone_mask * 255)
        gt["image"] = stem + ".png"
        with open(os.path.join(out_dir, stem + "_gt.json"), "w") as fh:
            json.dump(gt, fh, indent=2)
        manifest.append(stem)
    return manifest


if __name__ == "__main__":
    generate_dataset(settings.RAW_DIR, n_images=12)
    print("Synthetic dataset written to", settings.RAW_DIR)
