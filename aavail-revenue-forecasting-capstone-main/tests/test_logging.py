import json
from deployment.app import app
def test_logging_creates_entry(monkeypatch, tmp_path):
    from sklearn.dummy import DummyRegressor
    import joblib, numpy as np
    model = DummyRegressor(strategy="mean")
    X = np.array([[0.],[1.]])
    y = np.array([1., 1.])
    model.fit(X,y)
    mpath = tmp_path/"m.joblib"
    joblib.dump(model, str(mpath))
    monkeypatch.setenv("MODEL_PATH", str(mpath))
    logp = tmp_path/"predictions.log"
    monkeypatch.setenv("LOG_PATH", str(logp))

    app.config["TESTING"] = True
    client = app.test_client()
    payload = {"feature1": 0.1}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    with open(str(logp), "r", encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) >= 1
    entry = json.loads(lines[-1])
    assert "prediction" in entry
    assert "ts" in entry
