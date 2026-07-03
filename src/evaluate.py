"""
evaluate.py
===========
Phase 4 — Evaluate both models (baseline and augmented) on the test set.
Outputs metrics, confusion matrices, and per-class AP tables.

Run:
    python src/evaluate.py

Outputs saved to:  results/reports/
"""
import os
import sys

# ── Windows DLL fix — must be FIRST before any torch/ultralytics import ───────
import ctypes.util
_torch_lib = os.path.join(
    os.path.expanduser("~"),
    r"AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib"
)
if os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt  # headless backend — safe for servers
import numpy as np
import pandas as pd
import seaborn as sns
from ultralytics import YOLO

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
CONFIG_PATH   = PROJECT_ROOT / "configs" / "dataset.yaml"
BASELINE_PT   = PROJECT_ROOT / "models" / "baseline"  / "best.pt"
AUGMENTED_PT  = PROJECT_ROOT / "models" / "augmented" / "best.pt"
REPORTS_DIR   = PROJECT_ROOT / "results" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot", "Hot-Spot-Multi",
    "Shadowing", "Diode", "Diode-Multi", "Vegetation", "Soiling", "Offline-Module"
]

IMG_SIZE   = 640
CONF_THRES = 0.25
IOU_THRES  = 0.45
DEVICE     = "cpu"    # evaluation can run on CPU; change to "0" for GPU


def evaluate_model(weights_path: Path, model_name: str) -> dict:
    """Run YOLO val on test split and return metrics dict."""
    print(f"\n[INFO] Evaluating: {model_name}")
    print(f"  Weights: {weights_path}")

    if not weights_path.exists():
        print(f"  [SKIP] Weights not found — train the model first.")
        return {}

    model   = YOLO(str(weights_path))
    metrics = model.val(
        data    = str(CONFIG_PATH),
        split   = "test",
        imgsz   = IMG_SIZE,
        conf    = CONF_THRES,
        iou     = IOU_THRES,
        device  = DEVICE,
        plots   = True,
        save_json = True,
        project = str(REPORTS_DIR),
        name    = model_name,
        exist_ok = True,
    )

    # ── Extract key numbers ───────────────────────────────────────────────────
    results = {
        "model"        : model_name,
        "mAP50"        : float(metrics.box.map50),
        "mAP50_95"     : float(metrics.box.map),
        "precision"    : float(metrics.box.mp),
        "recall"       : float(metrics.box.mr),
        # Per-class AP@50
        "per_class_ap" : {
            CLASS_NAMES[i]: float(v)
            for i, v in enumerate(metrics.box.ap50)
            if i < len(CLASS_NAMES)
        },
    }

    print(f"\n  mAP@50     : {results['mAP50']:.4f}")
    print(f"  mAP@50-95  : {results['mAP50_95']:.4f}")
    print(f"  Precision  : {results['precision']:.4f}")
    print(f"  Recall     : {results['recall']:.4f}")

    return results


def plot_comparison(baseline: dict, augmented: dict):
    """Bar chart comparing key metrics between the two models."""
    if not baseline or not augmented:
        print("[WARN] One or both models have no results — skipping comparison chart.")
        return

    metrics  = ["mAP50", "mAP50_95", "precision", "recall"]
    labels   = ["mAP@50", "mAP@50-95", "Precision", "Recall"]
    b_vals   = [baseline.get(m, 0) for m in metrics]
    a_vals   = [augmented.get(m, 0) for m in metrics]

    x      = np.arange(len(labels))
    width  = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    bars1 = ax.bar(x - width/2, b_vals, width, label="Baseline (No Aug)",
                   color="#e74c3c", alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width/2, a_vals, width, label="Augmented (Mosaic+MixUp)",
                   color="#2ecc71", alpha=0.85, edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color="white", fontsize=9)

    ax.set_ylabel("Score", color="white")
    ax.set_title("Baseline vs Augmented Model — Detection Metrics",
                 color="white", fontsize=13, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white")
    ax.set_ylim(0, 1.1)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.legend(facecolor="#222", labelcolor="white", edgecolor="#555")

    plt.tight_layout()
    out = REPORTS_DIR / "model_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n[INFO] Comparison chart saved → {out}")


def plot_per_class_ap(baseline: dict, augmented: dict):
    """Grouped bar chart of per-class AP@50."""
    if not baseline or not augmented:
        return

    b_ap = baseline.get("per_class_ap", {})
    a_ap = augmented.get("per_class_ap", {})
    classes = list(b_ap.keys())

    if not classes:
        return

    b_vals = [b_ap.get(c, 0) for c in classes]
    a_vals = [a_ap.get(c, 0) for c in classes]
    x      = np.arange(len(classes))
    width  = 0.38

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#0f0f0f")
    ax.set_facecolor("#1a1a1a")

    ax.bar(x - width/2, b_vals, width, label="Baseline",
           color="#e74c3c", alpha=0.85, edgecolor="white", linewidth=0.4)
    ax.bar(x + width/2, a_vals, width, label="Augmented",
           color="#3498db", alpha=0.85, edgecolor="white", linewidth=0.4)

    ax.set_ylabel("AP@50", color="white")
    ax.set_title("Per-Class Average Precision @ IoU 0.50",
                 color="white", fontsize=13, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right", color="white", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.legend(facecolor="#222", labelcolor="white", edgecolor="#555")
    ax.axhline(0.5, color="#888", linestyle="--", linewidth=0.8, alpha=0.6)

    plt.tight_layout()
    out = REPORTS_DIR / "per_class_ap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[INFO] Per-class AP chart saved → {out}")


def save_report(results_list: list):
    """Write a text + JSON summary report."""
    # JSON
    json_path = REPORTS_DIR / "eval_results.json"
    with open(json_path, "w") as f:
        json.dump(results_list, f, indent=2)
    print(f"[INFO] JSON results saved → {json_path}")

    # Text table
    txt_path = REPORTS_DIR / "eval_summary.txt"
    with open(txt_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write(" Solar PV Fault Detection — Evaluation Summary\n")
        f.write("=" * 60 + "\n\n")
        for r in results_list:
            if not r:
                continue
            f.write(f"Model : {r['model']}\n")
            f.write(f"  mAP@50     : {r['mAP50']:.4f}\n")
            f.write(f"  mAP@50-95  : {r['mAP50_95']:.4f}\n")
            f.write(f"  Precision  : {r['precision']:.4f}\n")
            f.write(f"  Recall     : {r['recall']:.4f}\n")
            f.write("\n  Per-class AP@50:\n")
            for cls, ap in r.get("per_class_ap", {}).items():
                f.write(f"    {cls:20s}: {ap:.4f}\n")
            f.write("\n")
    print(f"[INFO] Text summary saved → {txt_path}")


def main():
    print("=" * 60)
    print(" Model Evaluation")
    print("=" * 60)

    baseline  = evaluate_model(BASELINE_PT,  "baseline")
    augmented = evaluate_model(AUGMENTED_PT, "augmented")

    results_list = [r for r in [baseline, augmented] if r]
    save_report(results_list)
    plot_comparison(baseline, augmented)
    plot_per_class_ap(baseline, augmented)

    print("\n" + "=" * 60)
    print(" Evaluation complete!")
    print(f"  Reports in: {REPORTS_DIR}")
    print("=" * 60)
    print("\nNext step → python src/infer_sahi.py")


if __name__ == "__main__":
    main()
