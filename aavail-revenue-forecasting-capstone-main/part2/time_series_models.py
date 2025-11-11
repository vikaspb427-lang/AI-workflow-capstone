"""
time_series_models.py

Provides functions to:
- transform daily revenue into supervised examples that predict next 30-day revenue
- train baseline (Prophet) and RandomForest models
- save models to models/ as candidate and baseline

Usage:
    python -m part2.time_series_models --features part1/daily_top.csv --out models/
Note: This script is intentionally lightweight for the capstone template; for real data
you should tune hyperparameters and handle more edge cases.
"""
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

def create_supervised_from_daily(daily_df, country_col="country", date_col="date", amount_col="revenue", horizon=30):
    # daily_df expected to have daily revenue per country
    df = daily_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([country_col, date_col])
    # compute rolling features: last 7-day sum, last 30-day sum, lags
    df["sum_7"] = df.groupby(country_col)[amount_col].rolling(7, min_periods=1).sum().reset_index(level=0, drop=True)
    df["sum_30"] = df.groupby(country_col)[amount_col].rolling(30, min_periods=1).sum().reset_index(level=0, drop=True)
    # target: future horizon sum
    df["target_30"] = df.groupby(country_col)[amount_col].rolling(horizon, min_periods=1).sum().shift(-horizon+1).reset_index(level=0, drop=True)
    # drop rows where target is NaN (i.e., near the end)
    df = df.dropna(subset=["target_30"])
    return df

def train_random_forest(X, y, out_path="models/candidate_rf.joblib"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    joblib.dump(model, out_path)
    return out_path

def train_prophet_baseline(daily_df, country, date_col="date", amount_col="revenue", out_path="models/baseline_prophet_{country}.joblib"):
    if not PROPHET_AVAILABLE:
        raise RuntimeError("Prophet package not available in environment")
    df = daily_df[daily_df["country"]==country][[date_col, amount_col]].rename(columns={date_col:"ds", amount_col:"y"})
    m = Prophet()
    m.fit(df)
    joblib.dump(m, out_path.format(country=country))
    return out_path.format(country=country)

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    return {"mae": mean_absolute_error(y_test, preds)}

def train_global_models_from_daily(daily_csv, out_dir="models", test_size=0.2):
    df = pd.read_csv(daily_csv, parse_dates=["date"])
    sup = create_supervised_from_daily(df)
    # feature columns
    features = ["sum_7","sum_30"]
    X = sup[features].values
    y = sup["target_30"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    candidate_path = train_random_forest(X_train, y_train, out_path=os.path.join(out_dir, "candidate_rf.joblib"))
    cand = joblib.load(candidate_path)
    metrics = evaluate_model(cand, X_test, y_test)
    # attempt Prophet baseline per-top country (if available)
    baseline_paths = {}
    if PROPHET_AVAILABLE:
        top_countries = df["country"].value_counts().head(3).index.tolist()
        for c in top_countries:
            try:
                ppath = train_prophet_baseline(df, c, out_path=os.path.join(out_dir, f"baseline_prophet_{c}.joblib"))
                baseline_paths[c] = ppath
            except Exception as e:
                baseline_paths[c] = str(e)
    return {"candidate": candidate_path, "metrics": metrics, "baseline": baseline_paths}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--daily", required=True, help="CSV with daily revenue (columns: date,country,revenue)")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()
    print(train_global_models_from_daily(args.daily, out_dir=args.out))
