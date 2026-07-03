# 🌞 Aerial-ThermNet: Solar PV Fault Detection with YOLOv8 + SAHI

**Minor Project | JIIT | 23102027 - Laukik Saxena**

A deep learning pipeline for detecting micro-faults in solar photovoltaic panels from infrared drone imagery, using YOLOv8 enhanced with Slicing Aided Hyper Inference (SAHI) to overcome the small-object detection bottleneck.

---

## 📁 Project Structure

```
solar_fault_detector/
├── data/
│   ├── raw/                        # Put your InfraredSolarModules dataset here
│   └── processed/
│       ├── images/{train,val,test}
│       └── labels/{train,val,test}
├── src/
│   ├── prepare_dataset.py          # Step 1: Convert classification → detection labels
│   ├── train.py                    # Step 2: Train YOLOv8 baseline
│   ├── train_augmented.py          # Step 3: Train with augmentations
│   ├── evaluate.py                 # Step 4: Evaluate both models
│   ├── infer_sahi.py               # Step 5: Run SAHI inference
│   └── compare_results.py          # Step 6: Visualize baseline vs SAHI
├── configs/
│   └── dataset.yaml                # YOLO dataset config
├── models/                         # Saved model weights go here
├── results/
│   ├── detections/
│   └── reports/
├── app/
│   └── streamlit_app.py            # Web UI
├── notebooks/
│   └── EDA.ipynb                   # Exploratory Data Analysis
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
- Dataset: [InfraredSolarModules by Raptor Maps](https://github.com/RaptorMaps/InfraredSolarModules)
- Download and place it in `data/raw/` so that you have:
  ```
  data/raw/InfraredSolarModules/
  ├── Cell/
  ├── Cell-Multi/
  ├── Cracking/
  ├── Hot-Spot/
  ├── Hot-Spot-Multi/
  ├── Shadowing/
  ├── Diode/
  ├── Diode-Multi/
  ├── Vegetation/
  ├── Soiling/
  ├── Offline-Module/
  └── No-Anomaly/
  ```

---

## 🚀 Running the Pipeline (Step by Step)

```bash
# Step 1 — Prepare & split dataset into YOLO format
python src/prepare_dataset.py

# Step 2 — Train YOLOv8 baseline (no augmentation)
python src/train.py

# Step 3 — Train with augmentation (MixUp + Mosaic)
python src/train_augmented.py

# Step 4 — Evaluate both models (mAP, F1, confusion matrix)
python src/evaluate.py

# Step 5 — Run SAHI inference on test images
python src/infer_sahi.py

# Step 6 — Generate comparison report
python src/compare_results.py

# Step 7 — Launch Streamlit web app
streamlit run app/streamlit_app.py
```

---

## 🧠 Technical Highlights

| Problem | Solution |
|---|---|
| Small object detection failure | SAHI slicing (640×640 patches, 20% overlap) |
| Class imbalance (99% healthy) | Mosaic + MixUp augmentation |
| Slow inference | YOLOv8-Nano (edge-optimized) |
| Evaluation pitfall | mAP@50 instead of plain accuracy |

---

## 📊 Expected Results

| Model | mAP@50 | Small Fault Recall |
|---|---|---|
| YOLOv8-Nano Baseline | ~0.55 | Low |
| YOLOv8-Nano + Augmentation | ~0.65 | Medium |
| YOLOv8 + SAHI | ~0.75+ | **High** |

---

## 💬 Recruiter Pitch

> *"I built a computer vision system for solar farms that addressed the small-object detection bottleneck. I improved detection of micro-faults over standard baseline models using Slicing Aided Hyper Inference (SAHI), with YOLOv8 trained on the InfraredSolarModules dataset — achieving measurably higher mAP@50 on rare fault classes like Cell hotspots and Bypass Diode failures."*
