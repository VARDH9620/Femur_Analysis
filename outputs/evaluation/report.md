# Segmentation & Localisation Evaluation Report (`test` split)

> **Research Visualization Only:** Metrics below quantify segmentation and anatomical landmark agreement against ground-truth labels on research data. No clinical or osteoporosis diagnosis is performed.

## Configuration & Caveats
- **Images Evaluated**: `n = 19` (small held-out cohort — interpret confidence intervals accordingly).
- **Device / Commit**: `cuda` | Git `38ac2e1` | Seed `42`
- **Settings**: `models=both`, `ultra=True`, `tta=True`, `scales=[512, 640]`
- **Pixel Spacing Assumption**: `0.175 mm/px` (assumed when DICOM `PixelSpacing` is absent).
- **Binary vs Solid-Bone Definition**: `unet_binary_dice` compares `best_bone_v2.pt` directly against `*_gtmask.png` (which includes `PelvicBrim`). `unet_solid_bone_dice` excludes class `13` (`PelvicBrim`) from both 19-class prediction and `*_gtmask19.png`.

## Aggregate Metrics
| Metric | Mean | Std | Median | Min | Max | 95% Bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| `unet_binary_dice` | 0.9821 | 0.0075 | 0.9845 | 0.9611 | 0.9907 | [0.9785, 0.9850] |
| `unet_binary_iou` | 0.9650 | 0.0143 | 0.9695 | 0.9252 | 0.9815 | [0.9580, 0.9705] |
| `unet_binary_precision` | 0.9789 | 0.0087 | 0.9813 | 0.9584 | 0.9892 | [0.9749, 0.9825] |
| `unet_binary_recall` | 0.9854 | 0.0089 | 0.9883 | 0.9620 | 0.9948 | [0.9810, 0.9889] |
| `unet_binary_hd95_px` | 67.6415 | 30.1233 | 68.0000 | 24.0832 | 135.6245 | [55.2291, 80.9019] |
| `unet_binary_hd95_mm` | 11.8373 | 5.2716 | 11.9000 | 4.2146 | 23.7343 | [9.6651, 14.1578] |
| `unet_solid_bone_dice` | 0.9578 | 0.0280 | 0.9690 | 0.8717 | 0.9799 | [0.9445, 0.9689] |
| `unet_solid_bone_iou` | 0.9202 | 0.0490 | 0.9399 | 0.7726 | 0.9606 | [0.8970, 0.9401] |
| `multi_mean_dice` | 0.8723 | 0.0539 | 0.8962 | 0.7511 | 0.9379 | [0.8469, 0.8961] |
| `multi_mean_iou` | 0.7985 | 0.0659 | 0.8275 | 0.6542 | 0.8864 | [0.7676, 0.8277] |
| `unet_femur_l_dice` | 0.9667 | 0.0179 | 0.9706 | 0.9087 | 0.9847 | [0.9579, 0.9738] |
| `unet_femur_r_dice` | 0.9668 | 0.0250 | 0.9754 | 0.8832 | 0.9839 | [0.9543, 0.9761] |
| `baseline_dice` | 0.7986 | 0.0616 | 0.8027 | 0.6257 | 0.8994 | [0.7684, 0.8233] |
| `baseline_iou` | 0.6687 | 0.0821 | 0.6704 | 0.4553 | 0.8172 | [0.6301, 0.7024] |
| `baseline_precision` | 0.7343 | 0.0970 | 0.7328 | 0.4620 | 0.9243 | [0.6879, 0.7752] |
| `baseline_recall` | 0.8891 | 0.0656 | 0.9088 | 0.7664 | 0.9869 | [0.8598, 0.9170] |
| `baseline_hd95_px` | 264.9142 | 87.1312 | 231.8098 | 168.7602 | 447.7527 | [227.6222, 303.5799] |
| `baseline_hd95_mm` | 46.3600 | 15.2480 | 40.5667 | 29.5330 | 78.3567 | [39.8339, 53.1265] |
| `baseline_femur_l_dice` | 0.2123 | 0.0692 | 0.2328 | 0.0408 | 0.2896 | [0.1784, 0.2419] |
| `baseline_femur_r_dice` | 0.2117 | 0.0623 | 0.2250 | 0.0402 | 0.3079 | [0.1809, 0.2380] |
| `mean_landmark_err_px` | 10.8772 | 9.6496 | 9.0370 | 2.6970 | 44.3980 | [7.2455, 15.2949] |
| `mean_landmark_err_mm` | 1.9035 | 1.6888 | 1.5810 | 0.4720 | 7.7700 | [1.2678, 2.6767] |

## Paired Comparison (U-Net vs. Classical Baseline)
- Wilcoxon signed-rank test: statistically significant (p < 0.05) (p=3.81e-06).

## Per-Class 19-Class Results (Classes 1–18, Background Excluded)
| ID | Structure | Mean Dice | Std Dice | Mean IoU | GT Images | FP-Only |
|---:|---|---:|---:|---:|---:|---:|
| 1 | AcetabulumL | 0.8543 | 0.0383 | 0.7475 | 19 | 0 |
| 2 | AcetabulumR | 0.8241 | 0.1809 | 0.7265 | 19 | 0 |
| 3 | FemurL | 0.9667 | 0.0179 | 0.9361 | 19 | 0 |
| 4 | FemurR | 0.9668 | 0.0250 | 0.9367 | 19 | 0 |
| 5 | GreaterTrochanterL | 0.8576 | 0.2097 | 0.7863 | 19 | 0 |
| 6 | GreaterTrochanterR | 0.8809 | 0.1770 | 0.8149 | 19 | 0 |
| 7 | IliumL | 0.9764 | 0.0055 | 0.9539 | 19 | 0 |
| 8 | IliumR | 0.9714 | 0.0138 | 0.9446 | 19 | 0 |
| 9 | IschiumL | 0.9426 | 0.0375 | 0.8935 | 19 | 0 |
| 10 | IschiumR | 0.9484 | 0.0251 | 0.9029 | 19 | 0 |
| 11 | LesserTrochanterL | 0.7286 | 0.2709 | 0.6272 | 19 | 0 |
| 12 | LesserTrochanterR | 0.8314 | 0.1728 | 0.7374 | 19 | 0 |
| 13 | PelvicBrim | 0.8928 | 0.1399 | 0.8288 | 19 | 0 |
| 14 | PubisL | 0.9214 | 0.0739 | 0.8611 | 19 | 0 |
| 15 | PubisR | 0.9050 | 0.1625 | 0.8515 | 19 | 0 |
| 16 | Sacrum-Coccyx | 0.8257 | 0.1096 | 0.7156 | 19 | 0 |
| 17 | TearDropL | 0.7116 | 0.1002 | 0.5612 | 19 | 0 |
| 18 | TearDropR | 0.6960 | 0.1273 | 0.5478 | 19 | 0 |

## Mean Stage Timing (ms)
| Stage | Mean (ms) | Std (ms) |
|---|---:|---:|
| `preprocess_ms` | 6.49 | 1.80 |
| `binary_inference_ms` | 118.14 | 45.39 |
| `multi_inference_ms` | 214.89 | 67.25 |
| `postprocess_ms` | 671.16 | 117.26 |
| `baseline_ms` | 140.98 | 24.73 |
