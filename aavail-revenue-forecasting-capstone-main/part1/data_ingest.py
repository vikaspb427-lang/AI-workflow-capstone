"""
data_ingest.py
Template for data ingestion function used in capstone.
"""
import os
import pandas as pd

def load_data(path):
    """Load raw CSV or JSON files from `path` and return a DataFrame"""
    if os.path.isfile(path):
        if path.endswith(".csv"):
            return pd.read_csv(path)
        elif path.endswith(".json"):
            return pd.read_json(path)
    else:
        frames = []
        for fname in os.listdir(path):
            if fname.endswith(".json") or fname.endswith(".csv"):
                p = os.path.join(path, fname)
                if fname.endswith(".csv"):
                    frames.append(pd.read_csv(p))
                else:
                    frames.append(pd.read_json(p))
        if frames:
            return pd.concat(frames, ignore_index=True)
    raise FileNotFoundError("No data files found in " + path)

def clean_data(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for c in ["date", "timestamp", "ts"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.drop_duplicates()
    return df

def save_feature_matrix(df, out_path="feature_matrix.csv"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", default="feature_matrix.csv")
    args = parser.parse_args()
    df = load_data(args.input)
    df = clean_data(df)
    save_feature_matrix(df, args.out)
    print("Saved:", args.out)
