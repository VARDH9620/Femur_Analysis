"""Module 1b - Image quality assessment.

Produces objective quality metrics and an Acceptable / Review required
status that is carried through to the CSV report schema.
"""

import cv2
import numpy as np


def assess_quality(image):
    """Compute quality metrics for an 8-bit grayscale image.

    Returns dict with mean intensity, std (contrast), Laplacian-variance
    sharpness score, over-/under-exposure fractions, artefact count and a
    quality_status string ('Acceptable' or 'Review required').
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_i = float(np.mean(gray))
    std_i = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    over_frac = float(np.count_nonzero(gray >= 250) / gray.size)
    under_frac = float(np.count_nonzero(gray <= 5) / gray.size)

    otsu_thr, _ = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (gray > otsu_thr + 60).astype(np.uint8) * 255
    n_art, _ = cv2.connectedComponents(bright)
    artifact_candidates = max(0, int(n_art) - 1)

    from classical import settings as s
    checks = {
        "sharpness": sharpness >= s.SHARPNESS_MIN_LAPLACIAN_VAR,
        "contrast": std_i >= s.CONTRAST_MIN_STD,
        "overexposure": over_frac <= s.OVEREXPOSURE_FRACTION_MAX,
        "underexposure": under_frac <= s.UNDEREXPOSURE_FRACTION_MAX,
    }
    status = "Acceptable" if all(checks.values()) else "Review required"
    return {
        "mean_intensity": mean_i,
        "std_intensity": std_i,
        "contrast": std_i,
        "sharpness_laplacian_var": sharpness,
        "overexposure_fraction": over_frac,
        "underexposure_fraction": under_frac,
        "artifact_candidates": artifact_candidates,
        "checks_passed": checks,
        "quality_status": status,
    }
