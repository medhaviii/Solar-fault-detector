"""
prepare_dataset.py
==================
Converts the JSON-based InfraredSolarModules dataset into YOLO detection format.

Dataset format:
    data/raw/InfraredSolarModules_5k/images/<id>.jpg
    data/raw/InfraredSolarModules_5k/module_metadata.json
    JSON: { "13357": {"image_filepath": "images/13357.jpg", "anomaly_class": "No-Anomaly"}, ... }

Run:
    python src/prepare_dataset.py

Outputs (written into data/processed/):
    images/{train,val,test}/<file>.jpg
    labels/{train,val,test}/<file>.txt  — YOLO format: class cx cy w h
"""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR      = PROJECT_ROOT / "data" / "raw" / "InfraredSolarModules_5k"
JSON_PATH    = RAW_DIR / "module_metadata.json"
PROC_DIR     = PROJECT_ROOT / "data" / "processed"

# ── Class map (must match configs/dataset.yaml) ────────────────────────────────
CLASS_MAP = {
    "Cell":           0,
    "Cell-Multi":     1,
    "Cracking":       2,
    "Hot-Spot":       3,
    "Hot-Spot-Multi": 4,
    "Shadowing":      5,
    "Diode":          6,
    "Diode-Multi":    7,
    "Vegetation":     8,
    "Soiling":        9,
    "Offline-Module": 10,
    # "No-Anomaly" → background class, class_id = -1 → empty label file
}

# ── Split ratios ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15 (remainder)

# ── Resize target ──────────────────────────────────────────────────────────────
TARGET_SIZE = (640, 640)   # width, height


def check_dataset():
    if not JSON_PATH.exists():
        print(f"\n[ERROR] JSON not found: {JSON_PATH}")
        print("Run python src/create_subset.py first.")
        sys.exit(1)
    print(f"[INFO] JSON found: {JSON_PATH}")


def create_output_dirs():
    for split in ("train", "val", "test"):
        (PROC_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROC_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    print("[INFO] Output directories ready.")


def make_yolo_label(class_id: int) -> str:
    """Bounding box = 90% of the image (the module crop fills the frame)."""
    return f"{class_id} 0.500000 0.500000 0.900000 0.900000"


def resize_image(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_CUBIC)


def main():
    print("=" * 60)
    print(" InfraredSolarModules (JSON) → YOLO Format Converter")
    print("=" * 60)

    check_dataset()
    create_output_dirs()

    # ── Load JSON ──────────────────────────────────────────────────────────────
    with open(JSON_PATH, "r") as f:
        metadata = json.load(f)

    print(f"[INFO] Total entries in JSON: {len(metadata)}")

    # ── Build entries list: (img_path, class_id) ──────────────────────────────
    all_entries = []
    skipped     = 0

    for key, entry in metadata.items():
        img_rel  = entry.get("image_filepath", "")
        cls_name = entry.get("anomaly_class", "")
        img_path = RAW_DIR / img_rel

        if not img_path.exists():
            skipped += 1
            continue

        class_id = CLASS_MAP.get(cls_name, -1)   # -1 = No-Anomaly / background
        all_entries.append((img_path, class_id, key))

    print(f"[INFO] Valid images found : {len(all_entries)}")
    if skipped:
        print(f"[WARN] Skipped (missing)  : {skipped}")

    # ── Class distribution ────────────────────────────────────────────────────
    from collections import Counter
    dist = Counter()
    for _, cid, _ in all_entries:
        dist[cid] += 1
    print("\n[INFO] Class distribution:")
    id_to_name = {v: k for k, v in CLASS_MAP.items()}
    id_to_name[-1] = "No-Anomaly"
    for cid in sorted(dist.keys()):
        print(f"  {id_to_name.get(cid, str(cid)):20s}: {dist[cid]}")

    # ── Shuffle and split ──────────────────────────────────────────────────────
    random.shuffle(all_entries)
    n     = len(all_entries)
    n_tr  = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": all_entries[:n_tr],
        "val":   all_entries[n_tr : n_tr + n_val],
        "test":  all_entries[n_tr + n_val:],
    }

    counts = {}
    for split_name, entries in splits.items():
        print(f"\n[INFO] Writing {split_name} ({len(entries)} images)…")
        counts[split_name] = len(entries)

        img_out = PROC_DIR / "images" / split_name
        lbl_out = PROC_DIR / "labels" / split_name

        for img_path, class_id, key in tqdm(entries, desc=split_name, unit="img"):
            # ── Load image ────────────────────────────────────────────────────
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # ── Ensure 3-channel (thermal images may be grayscale) ────────────
            if len(img.shape) == 2 or img.shape[2] == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            # ── Resize to 640×640 ─────────────────────────────────────────────
            img = resize_image(img)

            # ── Output filenames ──────────────────────────────────────────────
            stem    = f"id{key}_cls{class_id:02d}"
            out_img = img_out / f"{stem}.jpg"
            out_lbl = lbl_out / f"{stem}.txt"

            # ── Write image ───────────────────────────────────────────────────
            cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            # ── Write YOLO label ──────────────────────────────────────────────
            if class_id >= 0:
                out_lbl.write_text(make_yolo_label(class_id))
            else:
                out_lbl.write_text("")   # empty = background = no objects

    print("\n" + "=" * 60)
    print(" Dataset preparation complete!")
    print(f"  Train : {counts.get('train', 0)}")
    print(f"  Val   : {counts.get('val',   0)}")
    print(f"  Test  : {counts.get('test',  0)}")
    print(f"\n  Output: {PROC_DIR}")
    print("=" * 60)
    print("\nNext step → python src/train_augmented.py")


if __name__ == "__main__":
    main()
