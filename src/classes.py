#!/usr/bin/env python3
"""
Single Source of Truth for the 19-Class Pelvic & Proximal-Femur Taxonomy,
Visualization Color Palette (BGR), and Bilateral Symmetry Class Mapping.
"""

from typing import Dict, List, Tuple


NUM_CLASSES: int = 19

CLASS_NAMES: List[str] = [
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
    "TearDropL", "TearDropR",
]

COLOR_PALETTE: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),          # Background
    1: (255, 69, 0),       # AcetabulumL - Red-Orange
    2: (255, 140, 0),      # AcetabulumR - Dark Orange
    3: (255, 144, 30),     # FemurL - Dodger Blue (BGR)
    4: (255, 191, 0),      # FemurR - Deep Sky Blue (BGR)
    5: (0, 255, 127),      # GreaterTrochanterL - Spring Green
    6: (50, 205, 50),      # GreaterTrochanterR - Lime Green
    7: (255, 215, 0),      # IliumL - Gold
    8: (218, 165, 32),     # IliumR - Goldenrod
    9: (138, 43, 226),     # IschiumL - Blue Violet
    10: (148, 0, 211),     # IschiumR - Dark Violet
    11: (255, 105, 180),   # LesserTrochanterL - Hot Pink
    12: (255, 20, 147),    # LesserTrochanterR - Deep Pink
    13: (0, 255, 255),     # PelvicBrim - Cyan
    14: (60, 179, 113),    # PubisL - Medium Sea Green
    15: (32, 178, 170),    # PubisR - Light Sea Green
    16: (255, 0, 255),     # Sacrum-Coccyx - Magenta
    17: (238, 130, 238),   # TearDropL - Violet
    18: (216, 191, 216),   # TearDropR - Thistle
}

BILATERAL_SWAP_MAP: Dict[int, int] = {
    1: 2, 2: 1,      # AcetabulumL <-> AcetabulumR
    3: 4, 4: 3,      # FemurL <-> FemurR
    5: 6, 6: 5,      # GreaterTrochanterL <-> GreaterTrochanterR
    7: 8, 8: 7,      # IliumL <-> IliumR
    9: 10, 10: 9,    # IschiumL <-> IschiumR
    11: 12, 12: 11,  # LesserTrochanterL <-> LesserTrochanterR
    14: 15, 15: 14,  # PubisL <-> PubisR
    17: 18, 18: 17,  # TearDropL <-> TearDropR
}

RIGHT_FEMUR_CLASSES: Tuple[int, ...] = (4, 6, 12)
LEFT_FEMUR_CLASSES: Tuple[int, ...] = (3, 5, 11)
RIGHT_TROCH_CLASSES: Tuple[int, ...] = (6, 12)
LEFT_TROCH_CLASSES: Tuple[int, ...] = (5, 11)
