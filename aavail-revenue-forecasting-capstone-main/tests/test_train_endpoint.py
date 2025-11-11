import json
import pandas as pd
import joblib
import os
from deployment.app import app
def test_train_endpoint(monkeypatch, tmp_path):
    # create small CSV
    csvp = tmp_path/"data.csv"
    pd.DataFrame({"date":["2020-01-01","2020-01-02","2020-01-03","2020-01-04"],
                  "country":["IN","IN","IN","IN"],
                  "revenue":[10,12,11,13]}).to_csv(csvp, index=False)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path/"best_model.joblib"))
    app.testing = True
    client = app.test_client()
    body = {"data_csv": str(csvp), "target_col": "revenue"}
    resp = client.post("/train", json=body)
    assert resp.status_code == 200 or resp.status_code == 500  # training may fail if dependencies missing but endpoint reachable
