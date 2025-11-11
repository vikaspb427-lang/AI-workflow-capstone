"""
Evaluate multiple models (baseline vs candidate) and save comparison plot.
"""
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_absolute_error

def load_models(baseline_path, candidate_path):
    return joblib.load(baseline_path), joblib.load(candidate_path)

def compare_models(baseline, candidate, X, y, out_png="reports/figures/model_vs_baseline.png"):
    pred_b = baseline.predict(X)
    pred_c = candidate.predict(X)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.figure(figsize=(8,4))
    plt.plot(y.values, label="actual")
    plt.plot(pred_b, label="baseline", linestyle="--")
    plt.plot(pred_c, label="candidate", linestyle=":")
    plt.legend()
    plt.title("Model vs Baseline")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    return {"baseline_mae": mean_absolute_error(y, pred_b),
            "candidate_mae": mean_absolute_error(y, pred_c)}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    y = df[args.target]
    X = df.drop(columns=[args.target])
    baseline = joblib.load(args.baseline)
    candidate = joblib.load(args.candidate)
    print(compare_models(baseline, candidate, X, y))
