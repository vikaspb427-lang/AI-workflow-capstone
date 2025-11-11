"""
EDA script (Jupytext-friendly .py)
Saves simple plots to part1/figs/
"""
import pandas as pd
import matplotlib.pyplot as plt
import os

def quick_eda(df, out_dir="part1/figs"):
    os.makedirs(out_dir, exist_ok=True)
    print(df.head())
    print(df.info())
    print(df.describe())
    # example plots if suitable columns exist
    if "date" in df.columns and df.select_dtypes(include="number").shape[1] > 0:
        num = df.select_dtypes(include="number").columns[0]
        ts = df.set_index("date")[num].resample("D").sum()
        plt.figure()
        ts.plot()
        plt.title(f"Time series of {num}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "timeseries.png"))
        plt.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.file)
    df = df.rename(columns={c:c.strip() for c in df.columns})
    quick_eda(df)
