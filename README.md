# Deep Learning Visual Surface Defect Detection & Quality Cost Analytics Platform

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)]()

A generalizable industrial deep-learning visual inspection and Cost-of-Quality (COQ) analytics system combining **domain-adaptable PyTorch CNN / Transfer Learning defect classification** (benchmarked on **NEU-DET**, achieving **`99.63%`** ResNet18 vs **`82.22%`** CustomCNN baseline accuracy) with a **6-table relational manufacturing schema**, **SQL analytics**, **Power BI export aggregates**, and an **interactive Streamlit inspection portal**.

---

## Project Overview
Automated visual defect classification is critical across manufacturing quality control—whether inspecting rolled steel, PCB solder joints, textiles, glass, or machined metal—because undetected defects drive scrap loss, rework labor, and machine downtime. While benchmarked on the **NEU-DET** steel surface dataset, the PyTorch training and preprocessing pipeline (`src/preprocessing.py`, `src/model.py`, `src/train.py`) accepts any folder-organized labeled image dataset (`<class_name>/*.bmp|*.jpg|*.png`) and bridges predictions to operational financials:

1. **Generalizable Deep Learning Visual Inspection Layer (`src/model.py`, `app/inference.py`):** Evaluates a scratch-trained **CustomCNN** baseline against transfer-learned **ResNet18** across 6 defect classes (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches` in the NEU-DET benchmark) and is readily retrainable on custom plant defect taxonomies.
2. **Operational & Financial Analytics Layer (`src/data_generation.py`, `sql/`):** Joins AI defect taxonomy with **1,500 production runs**, machine risk profiles, and unit economics (`$218,199.17` simulated COQ) to prioritize high-ROI engineering interventions.

> [!NOTE]
> **Real vs. Simulated Data:** Vision benchmarks are measured strictly on the **real NEU-DET benchmark dataset** (`1,800` images; held-out `n=270` test split). Manufacturing run logs, sensor telemetry, and Cost-of-Quality financials (`data/business/*.csv`) are **synthetically generated** (`src/data_generation.py`) for relational SQL/BI modeling. See [data/README.md](data/README.md).

---

## Verified Model Benchmarks & Evaluation (`n=270` Held-Out Test Split)

Evaluated via [`scripts/evaluate_and_export.py`](scripts/evaluate_and_export.py) on CPU using the stratified 70/15/15 split (`Train=1,260`, `Val=270`, **`Test=270`**, `45` images/class, no data augmentation leakage into val/test):

| Model Architecture | Test Loss | Accuracy | Weighted F1 | Macro F1 | CPU Latency / Image |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`CustomCNN` (Baseline)** | `0.4520` | **`82.22%`** | `0.8209` | `0.8209` | `12.27 ms` |
| **`ResNet18` (Transfer Learning)** | **`0.0402`** | **`99.63%`** | **`0.9963`** | **`0.9963`** | `16.34 ms` |

### Per-Class Held-Out F1 Scores (`n=45` per class)

| Defect Class | `CustomCNN` F1 | `ResNet18` F1 | Transfer Gain |
| :--- | :--- | :--- | :--- |
| `crazing` | `0.8800` | `1.0000` | `+0.1200` |
| `inclusion` | `0.7158` | `0.9890` | `+0.2732` |
| `patches` | `0.8095` | `1.0000` | `+0.1905` |
| `pitted_surface` | `0.7294` | `0.9888` | `+0.2594` |
| `rolled-in_scale` | `1.0000` | `1.0000` | `+0.0000` |
| `scratches` | `0.7907` | `1.0000` | `+0.2093` |

*On the `270`-image test split, ResNet18 made **only 1 misclassification** (`1 pitted_surface` predicted as `inclusion`), cutting test cross-entropy loss from `0.4520` to `0.0402`.*

![Confusion Matrices — CustomCNN vs ResNet18](reports/confusion_matrices.png)

### Key Manufacturing Analytics Findings (Synthetic 1,500-Run Simulation)
- **Overall Yield & COQ:** `523,143` units produced (`77,902` inspected, `1,435` defective = **`1.84%` overall defect rate**), driving **`$218,199.17`** total Cost of Quality (`$115,080.00` scrap, `$49,170.00` inspection, `$44,370.00` rework, `$9,579.17` downtime).
- **Highest-Risk Asset:** **`MCH-003` (`Finishing Line C (High Risk)`)** recorded `667` defects across `19,915` inspected units (**`3.35%` defect rate**, more than 3× higher than `MCH-001` at `0.97%`).
- **Top Pareto Cost Driver:** **`Pitted Surface`** accounted for **`$62,537.50`** direct COQ (`171` scrap units, `250` rework units across `43` defect events), followed by `Scratches` (`$51,051.00`) and `Rolled-in Scale` (`$45,965.67`).

### Limitations & Engineering Notes
- **Dataset Domain:** NEU-DET contains clean centered 200×200 grayscale steel patches captured under controlled lighting; real shop-floor camera feeds require domain adaptation, lighting normalization, and confidence thresholding.
- **Simulated ERP Linkage:** Financial COQ impact figures rely on synthetic cost tables rather than live SAP/MES ERP telemetry.
- **Preprocessing Parity:** Both training (`src/preprocessing.py`) and live inference (`app/inference.py`) broadcast `Normalize(mean=[0.485], std=[0.229])` consistently across converted 3-channel RGB images.

---

## Repository Directory Structure

```text
├── app/
│   ├── inference.py              # Model loader, preprocessing parity & COQ mapping
│   └── main.py                   # Streamlit interactive defect inspection & KPI dashboard
├── data/
│   ├── README.md                 # NEU-DET download instructions & synthetic schema docs
│   └── business/                 # Synthetic relational CSV tables (6 files)
├── models/                       # Trained checkpoints (.pth files gitignored for repo size)
├── notebooks/
│   └── 01_eda_and_model_evaluation.ipynb  # Model comparison & Pareto KPI notebook
├── reports/
│   ├── confusion_matrices.png    # Side-by-side CustomCNN vs ResNet18 test matrices
│   ├── evaluation_metrics.json   # Complete JSON evaluation & COQ output
│   └── powerbi_exports/          # machine_quality_summary.csv & defect_cost_pareto.csv
├── scripts/
│   └── evaluate_and_export.py    # Reproducible evaluation & BI export script
├── sql/
│   ├── schema.sql                # PostgreSQL relational DDL
│   └── business_queries.sql      # Analytical SQL queries (COQ, machine risk, shifts)
├── src/
│   ├── data_generation.py        # Deterministic synthetic COQ table generator (seed=42)
│   ├── db_setup.py               # Database ingestion utilities
│   ├── preprocessing.py          # Stratified NEU-DET loaders & train-only augmentations
│   ├── model.py                  # CustomCNN & TransferCNN (ResNet18) architectures
│   └── train.py                  # Training loop with checkpointing
├── tests/
│   └── test_pipeline.py          # Automated pytest checks
├── LICENSE                       # MIT License
└── requirements.txt              # Python dependencies
```

---

## Quick Start Instructions

### 1. Installation & Environment Setup
Clone the repository and install requirements:
```bash
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Install dependencies:
pip install -r requirements.txt
```

### 2. Synthetic Data Generation (Phase 0)
Generate the relational CSV datasets:
```bash
python src/data_generation.py
```
This generates 6 tables (`machines.csv`, `products.csv`, `production.csv`, `process_measurements.csv`, `defects.csv`, `quality_costs.csv`) inside `data/business/`.

### 3. Load NEU-DET Image Dataset
Download the [NEU Surface Defect Database from Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) and extract the images into:
`data/raw/NEU-DET/`

### 4. Database Setup (PostgreSQL)
Execute `sql/schema.sql` on your PostgreSQL database to create the table structure, then ingest the CSV files from `data/business/`.

### 5. Reproduce Benchmarks & BI Exports
Re-evaluate both models on the held-out NEU-DET split, regenerate `reports/confusion_matrices.png`, and export `reports/powerbi_exports/`:
```bash
python scripts/evaluate_and_export.py
```

### 6. Launch Interactive Streamlit App
Run the web app:
```bash
streamlit run app/main.py
```
Open your browser at `http://localhost:8501` to upload steel surface images and view real-time AI predictions and business recommendations!

### 7. Run Automated Test Suite
Run Pytest to verify model architectures, preprocessing transforms, and synthetic datasets:
```bash
pytest tests/ -v
```
*(Verified: `6 passed` in `tests/test_pipeline.py`.)*

---

## Analytics & Power BI Dashboard Exports
Processed BI tables are saved under `reports/powerbi_exports/` (`machine_quality_summary.csv` and `defect_cost_pareto.csv`) alongside PostgreSQL queries in `sql/business_queries.sql` for three dashboard views:
- **Executive Quality Overview:** Defect rates (`1.84%`), units produced (`523,143`), scrap vs. rework breakdown (`$218,199.17` total COQ).
- **Operational Root-Cause Analysis:** Line-level defect rate breakdown highlighting `MCH-003` (`3.35%`) and shift/sensor profiles.
- **Financial Impact Pareto:** Defect-level direct financial impact led by `Pitted Surface` (`$62,537.50`).

---

## License
Licensed under the **MIT License** — see [LICENSE](LICENSE).
