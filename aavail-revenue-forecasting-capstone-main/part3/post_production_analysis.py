"""
post_production_analysis.py

Analyzes relationship between model errors and business metric (revenue).
Produces a CSV and simple plots in reports/figures/
"""
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

def analyze_predictions(y_true, y_pred, out_prefix="reports/figures/postprod"):
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df["error"] = df["y_true"] - df["y_pred"]
    mae = mean_absolute_error(df["y_true"], df["y_pred"])
    # plot predicted vs actual
    plt.figure(figsize=(6,4))
    plt.scatter(df["y_true"], df["y_pred"], alpha=0.5)
    plt.plot([df["y_true"].min(), df["y_true"].max()], [df["y_true"].min(), df["y_true"].max()], "--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Pred vs Actual (MAE={mae:.2f})")
    plt.tight_layout()
    plt.savefig(out_prefix + "_pred_vs_actual.png")
    plt.close()
    # error distribution
    plt.figure(figsize=(6,4))
    df["error"].hist(bins=30)
    plt.title("Error distribution")
    plt.tight_layout()
    plt.savefig(out_prefix + "_error_dist.png")
    plt.close()
    # summary CSV
    df.to_csv(out_prefix + "_summary.csv", index=False)
    return {"mae": mae, "summary_csv": out_prefix + "_summary.csv"}

if __name__ == "__main__":
    import argparse, joblib
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_csv", required=True, help="CSV with columns y_true,y_pred")
    args = parser.parse_args()
    df = pd.read_csv(args.pred_csv)
    print(analyze_predictions(df["y_true"], df["y_pred"]))
