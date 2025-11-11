"""
model_train.py
Trains two candidate models: baseline (Dummy) and RandomForest; saves both.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
import os

def train_models(X, y, out_dir="models"):
    os.makedirs(out_dir, exist_ok=True)
    # baseline
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X, y)
    joblib.dump(baseline, os.path.join(out_dir, "baseline.joblib"))
    # candidate
    rf = RandomForestRegressor(n_estimators=50, random_state=42)
    rf.fit(X, y)
    joblib.dump(rf, os.path.join(out_dir, "candidate.joblib"))
    return os.path.join(out_dir, "baseline.joblib"), os.path.join(out_dir, "candidate.joblib")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV with features and target")
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    y = df[args.target]
    X = df.drop(columns=[args.target])
    train_models(X, y)
