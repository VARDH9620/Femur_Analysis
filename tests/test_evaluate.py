"""Unit & integration tests for evaluate.py (smoke test & determinism)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PELVIS_V5
from evaluate import run_evaluation


DATASET_AVAILABLE = (DATA_PELVIS_V5 / "test").exists()


@pytest.mark.skipif(not DATASET_AVAILABLE, reason="pelvis_xray.v5i.coco/test not available locally")
def test_evaluate_smoke_and_determinism(tmp_path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    summary_a = run_evaluation(
        data_root=DATA_PELVIS_V5,
        split="test",
        models_mode="both",
        use_ultra=True,
        use_tta=False,
        scales=[512],
        out_dir=out_a,
        max_images=2,
        device_arg="cpu",
        seed=42,
    )
    summary_b = run_evaluation(
        data_root=DATA_PELVIS_V5,
        split="test",
        models_mode="both",
        use_ultra=True,
        use_tta=False,
        scales=[512],
        out_dir=out_b,
        max_images=2,
        device_arg="cpu",
        seed=42,
    )

    assert summary_a["config"]["n_images"] == 2
    for fname in (
        "per_image_metrics.csv",
        "per_class_metrics.csv",
        "summary.json",
        "unet_vs_baseline.csv",
        "unet_vs_baseline.png",
        "per_class_dice.png",
        "timing.csv",
        "report.md",
    ):
        assert (out_a / fname).exists(), fname

    # Determinism: two runs with identical settings & seed produce identical per_image_metrics.csv
    csv_a = (out_a / "per_image_metrics.csv").read_text(encoding="utf-8")
    csv_b = (out_b / "per_image_metrics.csv").read_text(encoding="utf-8")
    assert csv_a == csv_b
