"""
train_augmented.py
==================
Phase 3 — Train YOLOv8-Small with heavy augmentation
(Mosaic, MixUp, Copy-Paste) to close the class-imbalance loophole.

This is the model that will subsequently be paired with SAHI for inference.

Run:
    python src/train_augmented.py

Outputs saved to:  models/augmented/
"""

import os
import sys
import shutil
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
MODEL_DIR    = PROJECT_ROOT / "models" / "augmented"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS      = 30
IMG_SIZE    = 416
BATCH_SIZE  = 32
WORKERS     = 0
LR0         = 0.005
LRF         = 0.01
PATIENCE    = 30
DEVICE      = "cpu"


def main():
    print("=" * 60)
    print(" YOLOv8 Augmented Training (Mosaic + MixUp)")
    print("=" * 60)
    print(f"  Device    : {DEVICE}")
    print(f"  Epochs    : {EPOCHS}")
    print(f"  Batch     : {BATCH_SIZE}")
    print(f"  Image size: {IMG_SIZE}")
    print()

    if not CONFIG_PATH.exists():
        print(f"[ERROR] Dataset config not found: {CONFIG_PATH}")
        sys.exit(1)

    # ── Load pretrained YOLOv8s ───────────────────────────────────────────────
    model = YOLO("yolov8s.pt")

    # ── Train with aggressive augmentation ───────────────────────────────────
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
        warmup_epochs = 5,

        # ── Key augmentations to address class imbalance ──────────────────────
        mosaic      = 1.0,    # ON — mixes 4 images; forces model to see rare faults more
        mixup       = 0.2,    # ON — blends 2 images at image level
        copy_paste  = 0.3,    # ON — pastes objects from other images

        # ── Geometric augmentations ───────────────────────────────────────────
        flipud      = 0.3,
        fliplr      = 0.5,
        degrees     = 15.0,
        translate   = 0.15,
        scale       = 0.5,
        shear       = 2.0,
        perspective = 0.0001,

        # ── Thermal-appropriate colour augmentations ──────────────────────────
        hsv_h       = 0.015,
        hsv_s       = 0.0,    # thermal images have no saturation
        hsv_v       = 0.4,    # vary brightness / temperature range

        # ── Regularisation ────────────────────────────────────────────────────
        weight_decay = 0.0005,
        dropout     = 0.0,
        label_smoothing = 0.05,  # helps with noisy class-boundary images

        # ── Misc ──────────────────────────────────────────────────────────────
        optimizer   = "AdamW",
        momentum    = 0.937,
        patience    = PATIENCE,
        save        = True,
        save_period = 10,
        val         = True,
        plots       = True,

        # ── Anchor-free tuning for small objects ──────────────────────────────
        # YOLOv8 is anchor-free; these control detection head sensitivity
        box         = 7.5,    # box loss weight
        cls         = 0.5,    # classification loss weight
        dfl         = 1.5,    # distribution focal loss weight
    )

    # ── Save best weights ─────────────────────────────────────────────────────
    best_weights = MODEL_DIR / "run" / "weights" / "best.pt"
    target       = MODEL_DIR / "best.pt"
    if best_weights.exists():
        shutil.copy(best_weights, target)
        print(f"\n[INFO] Best weights saved → {target}")

    print("\n" + "=" * 60)
    print(" Augmented training complete!")
    print(f"  Results in: {MODEL_DIR / 'run'}")
    print("=" * 60)
    print("\nNext step → python src/evaluate.py")


if __name__ == "__main__":
    main()
