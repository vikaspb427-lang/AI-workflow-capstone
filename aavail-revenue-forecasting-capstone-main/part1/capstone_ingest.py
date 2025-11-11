"""
capstone_ingest.py
- Reads JSON transaction files from a folder (e.g. the aavail repo 'data' directory)
- Normalizes keys, cleans invoice IDs, and returns a DataFrame of transactions
- Example usage:
    python -m part1.capstone_ingest --input ../aavail-data --out features.csv
"""
import os, json, pandas as pd
import argparse
from glob import glob
import re

def read_json_files(folder):
    files = glob(os.path.join(folder, "**", "*.json"), recursive=True)
    frames = []
    for f in files:
        try:
            # each file may contain either a list of records or newline-delimited JSON
            with open(f, "r", encoding="utf-8") as fh:
                text = fh.read().strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except Exception:
                    # try newline-delimited JSON
                    obj = [json.loads(l) for l in text.splitlines() if l.strip()]
            if isinstance(obj, dict):
                frames.append(pd.DataFrame([obj]))
            elif isinstance(obj, list):
                frames.append(pd.DataFrame(obj))
        except Exception as e:
            print(f"Warning: failed to read {f}: {e}")
    if not frames:
        raise FileNotFoundError(f"No JSON files found in {folder}")
    df = pd.concat(frames, ignore_index=True, sort=False)
    return df

def normalize_columns(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def clean_invoice_ids(df, col="invoice"):
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(r"[^0-9]", "", regex=True)
    return df

def coerce_types(df):
    df = df.copy()
    # common datetime columns
    for candidate in ["date", "invoice_date", "timestamp", "ts"]:
        if candidate in df.columns:
            df[candidate] = pd.to_datetime(df[candidate], errors="coerce")
    # ensure revenue-like column exists
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    elif "price" in df.columns and "quantity" in df.columns:
        df["amount"] = pd.to_numeric(df["price"], errors="coerce") * pd.to_numeric(df["quantity"], errors="coerce")
    return df

def add_country_standard(df, country_col="country"):
    df = df.copy()
    if country_col in df.columns:
        df[country_col] = df[country_col].str.upper().str.strip()
    return df

def aggregate_daily(df, date_col="date", amount_col="amount", country_col="country"):
    df = df.copy()
    if date_col not in df.columns:
        # try alternative names
        for c in df.columns:
            if "date" in c:
                date_col = c
                break
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    agg = df.dropna(subset=[date_col]).groupby([pd.Grouper(key=date_col, freq="D"), country_col])[amount_col].sum().reset_index()
    agg = agg.rename(columns={amount_col:"revenue"})
    return agg

def top_n_countries(agg_df, n=10, country_col="country"):
    total = agg_df.groupby(country_col)["revenue"].sum().reset_index().sort_values("revenue", ascending=False)
    top = total.head(n)[country_col].tolist()
    return top

def create_monthly_target(agg_df, date_col="date", country_col="country"):
    # agg_df expected to have a date column (daily) and revenue; produce monthly revenue per country
    df = agg_df.copy()
    df["month"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby([country_col, "month"])["revenue"].sum().reset_index().sort_values([country_col, "month"])
    # target is next month's revenue
    monthly["target_next_month"] = monthly.groupby(country_col)["revenue"].shift(-1)
    return monthly

def build_feature_matrix(monthly_df, lags=[1,2,3]):
    df = monthly_df.copy()
    df = df.sort_values(["country","month"])
    for lag in lags:
        df[f"rev_lag_{lag}"] = df.groupby("country")["revenue"].shift(lag)
    # rolling means
    df["rev_roll_3"] = df.groupby("country")["revenue"].shift(1).rolling(3).mean().reset_index(level=0, drop=True)
    # drop rows with missing lags/target
    df = df.dropna(subset=[f"rev_lag_{lags[-1]}", "target_next_month"])
    return df

def main(input_folder, out_path, n_top=10):
    raw = read_json_files(input_folder)
    raw = normalize_columns(raw)
    raw = clean_invoice_ids(raw)
    raw = coerce_types(raw)
    raw = add_country_standard(raw)
    # choose date column
    date_col = None
    for c in raw.columns:
        if "date" in c or "timestamp" in c or "ts" in c:
            date_col = c; break
    if date_col is None:
        raise ValueError("No date-like column found in data")
    daily = aggregate_daily(raw, date_col=date_col, amount_col="amount", country_col="country")
    top = top_n_countries(daily, n=n_top, country_col="country")
    daily_top = daily[daily["country"].isin(top)].copy()
    monthly = create_monthly_target(daily_top, date_col="date", country_col="country")
    features = build_feature_matrix(monthly)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    features.to_csv(out_path, index=False)
    print(f"Wrote feature matrix to {out_path} (rows={len(features)})")
    return out_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="folder with JSON transaction files")
    parser.add_argument("--out", default="part1/features.csv")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    main(args.input, args.out, n_top=args.top)
