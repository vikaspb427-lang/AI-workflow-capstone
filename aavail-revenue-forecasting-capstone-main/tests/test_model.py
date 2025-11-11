import joblib
import numpy as np
from sklearn.dummy import DummyRegressor

def test_model_predict(tmp_path):
    model = DummyRegressor(strategy="mean")
    X = np.array([[0.],[1.]])
    y = np.array([1., 1.])
    model.fit(X,y)
    p = tmp_path/"m.joblib"
    joblib.dump(model, str(p))
    loaded = joblib.load(str(p))
    preds = loaded.predict(np.array([[0.5]]))
    assert preds.shape[0] == 1
