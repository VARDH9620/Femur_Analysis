# Demo outputs

This folder contains sample results from running the pipeline on the
12-image phantom dataset (see `../data/raw/`).

## Files

- `overlays/` — annotated PNG overlays (segmentation mask + best-fit circle
  + centroid + scale bar + metric panel) for the left/right femoral heads.
- `gt_measurements_results.json` / `.csv` — morphometry computed from the
  ground-truth multiclass masks (`*_gtmask4.png`). Mean radius error vs the
  GT JSON is ~6% across 24 femoral heads; circularity 0.90-0.93.
- `inference_results.json` / `.csv` — morphometry from the trained UNet
  (40 epochs, val Dice 0.65).
- `training_history.json` — per-epoch train/val loss, Dice, HD95.
- `training_summary.json` — best checkpoint path + final Dice.
- `checkpoints/best_model.pt` — trained MONAI UNet (1.63M params).

## Reproduce

```bash
# Train (40 epochs, CPU ~5 min)
python train.py --epochs 40 --batch-size 2 --device cpu

# Inference on a directory
python infer.py --checkpoint outputs/checkpoints/best_model.pt \
                --input data/raw --output outputs/inference

# Morphometry from GT masks (auto-discovered)
python measure.py --input data/raw --mm-per-pixel 0.143 --fitter taubin
```
