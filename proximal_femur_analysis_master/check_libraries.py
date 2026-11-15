"""Environment verification (spec Section 4, Step 5)."""

import importlib
import sys

CORE = ["cv2", "numpy", "pandas", "matplotlib", "skimage", "scipy",
        "sklearn", "streamlit", "PIL", "pydicom", "reportlab", "pytest"]
OPTIONAL = ["torch", "torchvision", "ultralytics", "segmentation_models_pytorch"]


def main():
    ok = True
    print("Python:", sys.version.split()[0])
    for name in CORE:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", "available")
            print("  [ok] %-30s %s" % (name, version))
        except Exception as exc:                       # noqa: BLE001
            ok = False
            print("  [MISSING] %-30s (%s)" % (name, exc))
    for name in OPTIONAL:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", "available")
            print("  [optional ok] %-30s %s" % (name, version))
        except Exception:                              # noqa: BLE001
            print("  [optional not installed] %-30s (deep-learning "
                  "training/inference disabled; classical baselines used)"
                  % name)
    print("\nAll core libraries imported successfully!"
          if ok else "\nSome core libraries are missing - see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
