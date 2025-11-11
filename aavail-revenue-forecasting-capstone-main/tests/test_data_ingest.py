from part1.data_ingest import load_data, clean_data
import pandas as pd
def test_load_and_clean(tmp_path):
    csv = tmp_path/"sample.csv"
    pd.DataFrame({"date":["2020-01-01"], "A":[1]}).to_csv(csv, index=False)
    df = load_data(str(csv))
    out = clean_data(df)
    assert "date" in out.columns
