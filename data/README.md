# Dataset Provenance & Reproduction Guide

## Overview

This repository integrates **two distinct data layers** — a benchmark academic vision dataset for computer vision inspection, and a synthetically generated relational ERP/MES table schema for manufacturing Cost-of-Quality (COQ) analytics:

> [!IMPORTANT]
> **Real vs. Synthetic Data Distinction:**
> - **NEU-DET Surface Defect Images (`data/raw/NEU-DET/` or `data/business/raw/NEU-DET/`):** Public real-world grayscale inspection imagery (**1,800 images** across **6 defect classes**, 300 images per class) from Northeastern University.
> - **Manufacturing Operations & Cost Tables (`data/business/*.csv`):** **100% synthetically generated** (`src/data_generation.py`, seed `42`) across **1,500 production runs** to model scrap, rework, downtime, inspection cost, and machine-risk scenarios end-to-end.

---

## 1. NEU-DET Image Dataset (Vision Layer)

- **Classes (6):** `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`
- **Split Protocol (`src/preprocessing.py`):** Stratified **70% Train (`1,260`) / 15% Validation (`270`) / 15% Test (`270`)** with `random_state=42`. Augmentations (flips, ±15° rotation) are applied **only** to the training set.
- **Download Instructions:**
  1. Download the [NEU Surface Defect Database on Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).
  2. Extract the folder under `data/raw/NEU-DET/` (or `data/business/raw/NEU-DET/`). Both layouts (including `train/images/<class>/` and `validation/images/<class>/`) are auto-discovered by `load_neu_dataset_paths()`.

*Raw images and trained `.pth` model weights are excluded via `.gitignore` to keep the repository lightweight. A lightweight sample defect image is preserved at `data/sample/neu_det_sample.jpg` for instant testing.*

---

## 2. Synthetic Relational Manufacturing Data (`data/business/`)

Generated deterministically via:

```bash
python src/data_generation.py
```

| CSV Table | Records | Description |
| :--- | :--- | :--- |
| `machines.csv` | `5` | Production lines (`MCH-001`..`MCH-005`) with hourly downtime rates |
| `products.csv` | `4` | Steel SKUs (`PRD-101`..`PRD-104`) with unit manufacturing, rework & inspection costs |
| `production.csv` | `1,500` | Production run batches, volume produced, units inspected, and defect counts |
| `process_measurements.csv` | `1,500` | Roll temperature, line speed, pressure, and ambient humidity sensor readings |
| `defects.csv` | `146` | Defect events (`Pitted Surface`, `Scratches`, `Rolled-in Scale`, `Crazing`, `Patches`, `Inclusion`), severity, scrap & rework units |
| `quality_costs.csv` | `1,500` | Scrap, rework, downtime, inspection, and `total_quality_cost` (`$218,199.17` aggregate COQ) |

Cleaned BI-ready aggregations are exported to `reports/powerbi_exports/machine_quality_summary.csv` and `reports/powerbi_exports/defect_cost_pareto.csv`.

