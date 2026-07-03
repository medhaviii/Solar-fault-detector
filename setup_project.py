from pathlib import Path

PROJECT_NAME = "."

root = Path(PROJECT_NAME)

folders = [
    "app",
    "configs",
    "data/raw/InfraredSolarModules_5k/images",
    "data/processed/images/train",
    "data/processed/images/val",
    "data/processed/images/test",
    "data/processed/labels/train",
    "data/processed/labels/val",
    "data/processed/labels/test",
    "models/baseline",
    "models/augmented",
    "notebooks",
    "results/detections/standard",
    "results/detections/sahi",
    "results/detections/comparison",
    "results/reports",
    "src",
]

files = [
    "app/streamlit_app.py",
    "configs/dataset.yaml",
    "data/raw/InfraredSolarModules_5k/module_metadata.json",
    "src/prepare_dataset.py",
    "src/train.py",
    "src/train_augmented.py",
    "src/evaluate.py",
    "src/infer_sahi.py",
    "src/compare_results.py",
    "README.md",
    "requirements.txt",
]

for folder in folders:
    (root / folder).mkdir(parents=True, exist_ok=True)

for file in files:
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)

print("\nProject created successfully!")