"""YOLO localisation training (Ultralytics).

Usage:
    python training/train_yolo.py

Requires the `ultralytics` package and an annotated YOLO-format dataset
under yolo_dataset/ (or dataset/images + dataset/labels). The pretrained
nano model is used ONLY as initialisation; the detector must be trained or
fine-tuned on your own annotated data before use.
"""

import os

from classical import settings


def ensure_data_yaml(yolo_root="yolo_dataset"):
    """Write a data.yaml following the spec class mapping if missing."""
    os.makedirs(yolo_root, exist_ok=True)
    yaml_path = os.path.join(yolo_root, "data.yaml")
    if not os.path.exists(yaml_path):
        with open(yaml_path, "w") as fh:
            fh.write(
                "path: %s\n\ntrain: images/train\nval: images/val\n"
                "test: images/test\n\nnames:\n  0: Left_Femur\n"
                "  1: Right_Femur\n" % os.path.abspath(yolo_root))
    return yaml_path


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed. "
                         "pip install ultralytics (see requirements.txt).")

    yaml_path = ensure_data_yaml()
    if not os.path.exists(settings.YOLO_PRETRAINED):
        print("yolov8n.pt will be downloaded automatically by ultralytics.")

    model = YOLO(settings.YOLO_PRETRAINED)
    model.train(
        data=yaml_path,
        epochs=settings.YOLO_EPOCHS,
        imgsz=settings.YOLO_IMG_SIZE,
        batch=settings.YOLO_BATCH,
        optimizer=settings.YOLO_OPTIMIZER,
        lr0=settings.YOLO_LR0,
        seed=settings.YOLO_SEED,
        patience=settings.YOLO_PATIENCE,
        project=os.path.join("training", "results"),
        name="femur_detection",
    )
    # copy the best weights into models/best_detection.pt
    best = os.path.join("training", "results", "femur_detection", "weights",
                        "best.pt")
    if os.path.exists(best):
        import shutil

        shutil.copy(best, settings.YOLO_WEIGHTS)
        print("Best weights copied to", settings.YOLO_WEIGHTS)


if __name__ == "__main__":
    main()
