import pytest
import joblib
import numpy as np
from sklearn.dummy import DummyRegressor

@pytest.fixture(scope="session")
def dummy_model_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("models")/"dummy.joblib"
    model = DummyRegressor(strategy="mean")
    X = np.array([[0.],[1.]])
    y = np.array([1., 1.])
    model.fit(X,y)
    joblib.dump(model, str(p))
    return str(p)
