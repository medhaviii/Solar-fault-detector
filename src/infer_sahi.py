"""
infer_sahi.py
=============
Phase 5 — Run SAHI (Slicing Aided Hyper Inference) on test images.
SAHI slices each image into overlapping patches, runs YOLOv8 on each,
then merges detections via NMS — dramatically improving small-object recall.

Run:
    python src/infer_sahi.py

Outputs saved to:  results/detections/
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction, get_prediction
from sahi.utils.cv import read_image

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
WEIGHTS_PATH  = PROJECT_ROOT / "models" / "augmented" / "best.pt"
TEST_IMG_DIR  = PROJECT_ROOT / "data"    / "processed" / "images" / "test"
OUT_DIR       = PROJECT_ROOT / "results" / "detections"
OUT_DIR.mkdir(parents=True, exist_ok=True)

(OUT_DIR / "standard").mkdir(exist_ok=True)
(OUT_DIR / "sahi").mkdir(exist_ok=True)
(OUT_DIR / "comparison").mkdir(exist_ok=True)

# ── SAHI parameters ───────────────────────────────────────────────────────────
SLICE_HEIGHT   = 320   # height of each slice
SLICE_WIDTH    = 320   # width of each slice
OVERLAP_RATIO  = 0.2   # 20 % overlap between adjacent slices
CONF_THRESHOLD = 0.25
IOU_THRESHOLD  = 0.45

# ── Colour map for classes ────────────────────────────────────────────────────
CLASS_NAMES = [
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi",
    "Shadowing", "Diode", "Diode-Multi", "Vegetation", "Soiling", "Offline-Module"
]
# Map class index → BGR colour
CLASS_COLORS = {
    0:  (0,   255, 0),     # Cell         — green
    1:  (0,   200, 50),    # Cell-Multi
    2:  (0,   120, 255),   # Cracking     — orange-blue
    3:  (0,   0,   255),   # Hot-Spot     — red
    4:  (0,   0,   200),   # Hot-Spot-Multi
    5:  (255, 165, 0),     # Shadowing    — blue-orange
    6:  (255, 0,   0),     # Diode        — blue
    7:  (200, 0,   0),     # Diode-Multi
    8:  (0,   255, 255),   # Vegetation   — yellow
    9:  (255, 0,   255),   # Soiling      — magenta
    10: (128, 0,   128),   # Offline-Module — purple
}

# Number of test images to process (set to None for all)
MAX_IMAGES = 50


def load_model():
    """Load the SAHI-wrapped YOLOv8 model."""
    if not WEIGHTS_PATH.exists():
        print(f"[ERROR] Weights not found: {WEIGHTS_PATH}")
        print("Run python src/train_augmented.py first.")
        sys.exit(1)

    print(f"[INFO] Loading model from {WEIGHTS_PATH}")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type   = "yolov8",
        model_path   = str(WEIGHTS_PATH),
        confidence_threshold = CONF_THRESHOLD,
        device       = "cpu",   # change to "cuda:0" if GPU available
    )
    return detection_model


def draw_predictions_cv2(image_bgr: np.ndarray, predictions, title: str = "") -> np.ndarray:
    """
    Draw bounding boxes on image using OpenCV.
    predictions: list of sahi.prediction.ObjectPrediction
    Returns annotated copy.
    """
    img = image_bgr.copy()
    h, w = img.shape[:2]

    for pred in predictions:
        bbox  = pred.bbox          # sahi BoundingBox object
        label = pred.category.name
        score = pred.score.value
        cat_id = pred.category.id

        x1 = int(bbox.minx)
        y1 = int(bbox.miny)
        x2 = int(bbox.maxx)
        y2 = int(bbox.maxy)

        # Clamp to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w-1, x2), min(h-1, y2)

        color    = CLASS_COLORS.get(cat_id, (255, 255, 255))
        thick    = max(1, int(min(w, h) / 200))
        txt      = f"{label} {score:.2f}"
        font     = cv2.FONT_HERSHEY_SIMPLEX
        font_sc  = 0.45
        txt_thick = 1

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(txt, font, font_sc, txt_thick)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, txt, (x1 + 2, y1 - 4), font, font_sc,
                    (0, 0, 0), txt_thick, cv2.LINE_AA)

    if title:
        cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2, cv2.LINE_AA)

    return img


def run_standard_inference(model, img_path: Path) -> tuple:
    """Standard (no-slice) inference using SAHI's get_prediction."""
    result = get_prediction(
        image            = str(img_path),
        detection_model  = model,
        shift_amount     = [0, 0],
        full_shape       = None,
    )
    return result.object_prediction_list


def run_sahi_inference(model, img_path: Path) -> tuple:
    """Sliced inference using SAHI's get_sliced_prediction."""
    result = get_sliced_prediction(
        image            = str(img_path),
        detection_model  = model,
        slice_height     = SLICE_HEIGHT,
        slice_width      = SLICE_WIDTH,
        overlap_height_ratio = OVERLAP_RATIO,
        overlap_width_ratio  = OVERLAP_RATIO,
        # Postprocess: merge overlapping boxes from different slices
        postprocess_type         = "GREEDYNMM",   # Greedy NMM (better than NMS for touching boxes)
        postprocess_match_metric = "IOS",          # Intersection Over Smaller box
        postprocess_match_threshold = IOU_THRESHOLD,
        postprocess_class_agnostic  = False,
    )
    return result.object_prediction_list


def save_comparison(img_bgr, std_preds, sahi_preds, img_name: str):
    """Save a side-by-side comparison PNG."""
    std_img  = draw_predictions_cv2(img_bgr, std_preds,  "Standard YOLOv8")
    sahi_img = draw_predictions_cv2(img_bgr, sahi_preds, "YOLOv8 + SAHI")

    # Convert BGR → RGB for matplotlib
    std_rgb  = cv2.cvtColor(std_img,  cv2.COLOR_BGR2RGB)
    sahi_rgb = cv2.cvtColor(sahi_img, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0f0f0f")

    for ax, img_rgb, title, n_det in [
        (axes[0], std_rgb,  "Standard YOLOv8",  len(std_preds)),
        (axes[1], sahi_rgb, "YOLOv8 + SAHI",    len(sahi_preds)),
    ]:
        ax.imshow(img_rgb)
        ax.set_title(f"{title}\nDetections: {n_det}", color="white",
                     fontsize=11, pad=8)
        ax.axis("off")
        ax.set_facecolor("#1a1a1a")

    plt.suptitle(f"Comparison — {img_name}", color="#f0f0f0",
                 fontsize=12, y=1.01)
    plt.tight_layout()

    out = OUT_DIR / "comparison" / f"{Path(img_name).stem}_cmp.png"
    plt.savefig(out, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return out


def main():
    print("=" * 60)
    print(" SAHI Inference on Test Images")
    print("=" * 60)
    print(f"  Slice size   : {SLICE_HEIGHT} × {SLICE_WIDTH} px")
    print(f"  Overlap      : {OVERLAP_RATIO * 100:.0f}%")
    print(f"  Conf thresh  : {CONF_THRESHOLD}")
    print()

    if not TEST_IMG_DIR.exists():
        print(f"[ERROR] Test images not found: {TEST_IMG_DIR}")
        print("Run python src/prepare_dataset.py first.")
        sys.exit(1)

    # ── Collect images ────────────────────────────────────────────────────────
    extensions = ["*.jpg", "*.jpeg", "*.png"]
    test_images = []
    for ext in extensions:
        test_images.extend(sorted(TEST_IMG_DIR.glob(ext)))

    if not test_images:
        print(f"[ERROR] No images found in {TEST_IMG_DIR}")
        sys.exit(1)

    if MAX_IMAGES:
        test_images = test_images[:MAX_IMAGES]

    print(f"[INFO] Processing {len(test_images)} test images…")

    # ── Load model ────────────────────────────────────────────────────────────
    model = load_model()

    # ── Stats tracking ────────────────────────────────────────────────────────
    total_std  = 0
    total_sahi = 0

    # ── Per-image inference ───────────────────────────────────────────────────
    for idx, img_path in enumerate(test_images, 1):
        print(f"  [{idx:3d}/{len(test_images)}] {img_path.name}", end="  ")

        # Load image for OpenCV drawing
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print("SKIP (unreadable)")
            continue

        # ── Standard inference ────────────────────────────────────────────────
        std_preds  = run_standard_inference(model, img_path)
        # ── SAHI inference ────────────────────────────────────────────────────
        sahi_preds = run_sahi_inference(model, img_path)

        total_std  += len(std_preds)
        total_sahi += len(sahi_preds)

        print(f"Standard: {len(std_preds):2d} dets  |  SAHI: {len(sahi_preds):2d} dets")

        # ── Save individual annotated images ──────────────────────────────────
        std_ann  = draw_predictions_cv2(img_bgr, std_preds,  "Standard")
        sahi_ann = draw_predictions_cv2(img_bgr, sahi_preds, "SAHI")
        cv2.imwrite(str(OUT_DIR / "standard" / img_path.name), std_ann)
        cv2.imwrite(str(OUT_DIR / "sahi"     / img_path.name), sahi_ann)

        # ── Save comparison ───────────────────────────────────────────────────
        save_comparison(img_bgr, std_preds, sahi_preds, img_path.name)

    # ── Summary ───────────────────────────────────────────────────────────────
    n = len(test_images)
    print("\n" + "=" * 60)
    print(" Inference Summary")
    print(f"  Images processed : {n}")
    print(f"  Standard — total detections : {total_std}  (avg {total_std/max(n,1):.2f}/img)")
    print(f"  SAHI     — total detections : {total_sahi}  (avg {total_sahi/max(n,1):.2f}/img)")
    if total_std > 0:
        print(f"  SAHI improvement            : +{((total_sahi - total_std)/total_std)*100:.1f}% more detections")
    print(f"\n  Results in: {OUT_DIR}")
    print("=" * 60)
    print("\nNext step → python src/compare_results.py")


if __name__ == "__main__":
    main()
