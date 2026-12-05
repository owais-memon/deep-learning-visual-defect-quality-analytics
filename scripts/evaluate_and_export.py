"""
Reproducible Evaluation, Business Analytics Export & Executed Notebook Generator
for AI-Powered Manufacturing Quality Analytics & Cost Optimization.
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing import CLASSES, create_data_loaders
from src.model import CustomCNN, TransferCNN


def evaluate_models():
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader = create_data_loaders(batch_size=32, img_size=200)
    criterion = nn.CrossEntropyLoss()

    configs = [
        ("baseline_cnn", "CustomCNN (Baseline)", CustomCNN(num_classes=6), ROOT / "models" / "baseline_cnn.pth"),
        ("transfer_resnet18", "ResNet18 (Transfer Learning)", TransferCNN(num_classes=6, pretrained=False), ROOT / "models" / "transfer_resnet18.pth"),
    ]

    results = {"device": str(device), "test_split_size": len(test_loader.dataset), "classes": CLASSES, "models": {}}
    cms = {}

    for key, label, model, ckpt in configs:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device).eval()

        t0 = time.time()
        all_preds, all_labels = [], []
        total_loss = 0.0
        with torch.no_grad():
            for imgs, lbls in test_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = model(imgs)
                total_loss += criterion(out, lbls).item() * imgs.size(0)
                all_preds.extend(out.argmax(1).cpu().numpy())
                all_labels.extend(lbls.cpu().numpy())
        elapsed_ms = (time.time() - t0) * 1000.0

        n = len(all_labels)
        acc = float(accuracy_score(all_labels, all_preds))
        wp, wr, wf1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
        mp, mr, mf1, _ = precision_recall_fscore_support(all_labels, all_preds, average="macro", zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)
        cms[label] = cm
        per_class = classification_report(all_labels, all_preds, target_names=CLASSES, output_dict=True, zero_division=0)

        results["models"][key] = {
            "name": label,
            "test_loss": round(total_loss / n, 4),
            "accuracy": round(acc, 4),
            "weighted_precision": round(float(wp), 4),
            "weighted_recall": round(float(wr), 4),
            "weighted_f1": round(float(wf1), 4),
            "macro_f1": round(float(mf1), 4),
            "latency_ms_per_image": round(elapsed_ms / n, 2),
            "per_class_f1": {cls_name: round(float(per_class[cls_name]["f1-score"]), 4) for cls_name in CLASSES},
            "confusion_matrix": cm.tolist(),
        }

    # Plot side-by-side confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, (title, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
        ax.set_title(f"{title} — Held-Out Test Set (n={len(test_loader.dataset)})")
        ax.set_xlabel("Predicted Defect")
        ax.set_ylabel("True Defect")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)

    # Compute Manufacturing Business & Cost-of-Quality Summary from CSVs
    biz_dir = ROOT / "data" / "business"
    df_prod = pd.read_csv(biz_dir / "production.csv")
    df_mach = pd.read_csv(biz_dir / "machines.csv")
    df_def = pd.read_csv(biz_dir / "defects.csv")
    df_cost = pd.read_csv(biz_dir / "quality_costs.csv")

    merged_mach = df_prod.merge(df_mach, on="machine_id")
    mach_summary = (
        merged_mach.groupby(["machine_id", "machine_name"])
        .agg(
            total_runs=("production_id", "count"),
            units_produced=("units_produced", "sum"),
            inspection_units=("inspection_units", "sum"),
            defective_units=("defective_units", "sum"),
        )
        .reset_index()
    )
    mach_summary["defect_rate_pct"] = (mach_summary["defective_units"] / mach_summary["inspection_units"] * 100.0).round(2)

    pareto = (
        df_def.merge(df_cost, on="production_id")
        .groupby("defect_type")
        .agg(
            occurrences=("defect_id", "count"),
            scrap_units=("scrap_units", "sum"),
            rework_units=("rework_units", "sum"),
            direct_cost_usd=("total_quality_cost", "sum"),
        )
        .sort_values("direct_cost_usd", ascending=False)
        .reset_index()
    )

    pbi_dir = reports_dir / "powerbi_exports"
    pbi_dir.mkdir(parents=True, exist_ok=True)
    mach_summary.to_csv(pbi_dir / "machine_quality_summary.csv", index=False)
    pareto.to_csv(pbi_dir / "defect_cost_pareto.csv", index=False)

    biz_summary = {
        "total_production_runs": int(len(df_prod)),
        "total_units_produced": int(df_prod["units_produced"].sum()),
        "total_units_inspected": int(df_prod["inspection_units"].sum()),
        "total_defective_units": int(df_prod["defective_units"].sum()),
        "overall_defect_rate_pct": round(float(df_prod["defective_units"].sum() / df_prod["inspection_units"].sum() * 100.0), 2),
        "grand_total_quality_cost_usd": round(float(df_cost["total_quality_cost"].sum()), 2),
        "scrap_cost_usd": round(float(df_cost["scrap_cost"].sum()), 2),
        "rework_cost_usd": round(float(df_cost["rework_cost"].sum()), 2),
        "downtime_cost_usd": round(float(df_cost["downtime_cost"].sum()), 2),
        "inspection_cost_usd": round(float(df_cost["inspection_cost"].sum()), 2),
        "highest_risk_machine": mach_summary.sort_values("defect_rate_pct", ascending=False).iloc[0].to_dict(),
        "top_cost_defect": pareto.iloc[0].to_dict(),
    }
    results["manufacturing_business_analytics"] = biz_summary

    with open(reports_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Create and execute notebooks/01_eda_and_model_evaluation.ipynb with real captured stdout
    import contextlib
    import io

    nb_dir = ROOT / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    cell_sources = [
        [
            "import json\n",
            "with open('../reports/evaluation_metrics.json') as f:\n",
            "    metrics = json.load(f)\n",
            "for k, m in metrics['models'].items():\n",
            "    print(f\"{m['name']}: Accuracy={m['accuracy']:.4f}, Macro-F1={m['macro_f1']:.4f}, Latency={m['latency_ms_per_image']} ms/img\")\n",
        ],
        [
            "import pandas as pd\n",
            "mach = pd.read_csv('../reports/powerbi_exports/machine_quality_summary.csv')\n",
            "pareto = pd.read_csv('../reports/powerbi_exports/defect_cost_pareto.csv')\n",
            "print(mach.to_string(index=False))\n",
            "print()\n",
            "print(pareto.to_string(index=False))\n",
        ],
    ]
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AI-Powered Manufacturing Quality Analytics — EDA & Model Evaluation\n",
                "Evaluates CustomCNN vs. ResNet18 Transfer Learning on the NEU-DET held-out test set (n=270) and summarizes relational Cost-of-Quality (COQ) analytics.\n",
            ],
        }
    ]
    ns = {}
    orig_cwd = os.getcwd()
    try:
        os.chdir(nb_dir)
        for idx, src_lines in enumerate(cell_sources, start=1):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile("".join(src_lines), "01_eda_and_model_evaluation.ipynb", "exec"), ns, ns)
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": idx,
                    "metadata": {},
                    "outputs": [
                        {
                            "name": "stdout",
                            "output_type": "stream",
                            "text": [line + "\n" for line in buf.getvalue().rstrip("\n").splitlines()],
                        }
                    ],
                    "source": src_lines,
                }
            )
    finally:
        os.chdir(orig_cwd)

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    with open(nb_dir / "01_eda_and_model_evaluation.ipynb", "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print("=== DL EVALUATION & BUSINESS ANALYTICS COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    evaluate_models()

