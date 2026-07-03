"""
train.py
========
Phase 2 — Train the YOLOv8-Small baseline model.
No heavy augmentation.  This establishes the "loophole exists" baseline.

Run:
    python src/train.py

Outputs saved to:  models/baseline/
"""

import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

# ── Windows DLL fix ───────────────────────────────────────────────────────────
_torch_lib = os.path.join(os.path.expanduser("~"),
    r"AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib")
if os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "configs" / "dataset.yaml"
MODEL_DIR    = PROJECT_ROOT / "models" / "baseline"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS      = 30
IMG_SIZE    = 416
BATCH_SIZE  = 32      # reduce to 8 if you run out of VRAM
WORKERS     = 0
LR0         = 0.01    # initial learning rate
LRF         = 0.01    # final lr = LR0 * LRF
PATIENCE    = 20      # early-stopping patience
DEVICE      = "cpu"


def main():
    print("=" * 60)
    print(" YOLOv8 Baseline Training")
    print("=" * 60)
    print(f"  Device    : {DEVICE}")
    print(f"  Epochs    : {EPOCHS}")
    print(f"  Batch     : {BATCH_SIZE}")
    print(f"  Image size: {IMG_SIZE}")
    print(f"  Config    : {CONFIG_PATH}")
    print()

    if not CONFIG_PATH.exists():
        print(f"[ERROR] Dataset config not found: {CONFIG_PATH}")
        print("Run python src/prepare_dataset.py first.")
        sys.exit(1)

    # ── Load pretrained YOLOv8s (small, good balance speed/accuracy) ──────────
    model = YOLO("yolov8s.pt")   # auto-downloaded on first run (~22 MB)

    # ── Train ─────────────────────────────────────────────────────────────────
    results = model.train(
        data        = str(CONFIG_PATH),
        epochs      = EPOCHS,
        imgsz       = IMG_SIZE,
        batch       = BATCH_SIZE,
        workers     = WORKERS,
        device      = DEVICE,
        project     = str(MODEL_DIR),
        name        = "run",
        exist_ok    = True,

        # ── Learning rate ────────────────────────────────────────────────────
        lr0         = LR0,
        lrf         = LRF,
        warmup_epochs = 3,

        # ── Baseline: light augmentation only ────────────────────────────────
        mosaic      = 0.0,    # OFF — we want to prove baseline is weak
        mixup       = 0.0,    # OFF
        copy_paste  = 0.0,    # OFF
        flipud      = 0.0,
        fliplr      = 0.5,
        degrees     = 5.0,
        translate   = 0.1,
        scale       = 0.3,
        hsv_h       = 0.015,
        hsv_s       = 0.0,    # thermal → no saturation augmentation
        hsv_v       = 0.2,

        # ── Early stopping ────────────────────────────────────────────────────
        patience    = PATIENCE,

        # ── Save settings ─────────────────────────────────────────────────────
        save        = True,
        save_period = 10,
        val         = True,
        plots       = True,

        # ── Optimizer ─────────────────────────────────────────────────────────
        optimizer   = "AdamW",
        weight_decay = 0.0005,
        momentum    = 0.937,
    )

    # ── Copy best weights to a predictable location ───────────────────────────
    best_weights = MODEL_DIR / "run" / "weights" / "best.pt"
    target       = MODEL_DIR / "best.pt"
    if best_weights.exists():
        import shutil
        shutil.copy(best_weights, target)
        print(f"\n[INFO] Best weights saved → {target}")

    print("\n" + "=" * 60)
    print(" Baseline training complete!")
    print(f"  Results in: {MODEL_DIR / 'run'}")
    print("=" * 60)
    print("\nNext step → python src/train_augmented.py")


if __name__ == "__main__":
    main()
