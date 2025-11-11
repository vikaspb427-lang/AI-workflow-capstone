"""
Flask app to serve predictions. Reads MODEL_PATH and LOG_PATH from environment variables.
Logs prediction events as JSON lines for easy parsing.
"""
import os
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import json
from time import time
from threading import Lock

app = Flask(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "models/best_model.joblib")
LOG_PATH = os.getenv("LOG_PATH", "logs/predictions.log")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")

_log_lock = Lock()
_model = None

def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model

def write_log(entry):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with _log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

@app.before_first_request
def startup():
    load_model()

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status":"ok", "model_path": MODEL_PATH, "model_version": MODEL_VERSION})

@app.route("/predict", methods=["POST"])
def predict():
    # Accept JSON body as a single record or list of records
    start = time()
    data = request.get_json(force=True)
    single = False
    if isinstance(data, dict):
        df = pd.DataFrame([data])
        single = True
    elif isinstance(data, list):
        df = pd.DataFrame(data)
    else:
        return jsonify({"error":"Invalid input format, send JSON object or array"}), 400

    model = load_model()
    try:
        preds = model.predict(df)
        preds_list = [float(x) for x in preds]
    except Exception as e:
        return jsonify({"error":"Model prediction failed", "details": str(e)}), 500

    latency = time() - start
    # Log the call
    log_entry = {
        "ts": pd.Timestamp.utcnow().isoformat(),
        "model_version": MODEL_VERSION,
        "input_shape": df.shape,
        "prediction": preds_list,
        "latency_seconds": latency
    }
    try:
        write_log(log_entry)
    except Exception:
        pass

    if single:
        return jsonify({"prediction": preds_list})
    return jsonify({"predictions": preds_list})

@app.route("/predict_by_country", methods=["POST"])
def predict_by_country():
    data = request.get_json(force=True)
    country = data.get("country")
    if country is None or country == "all":
        return predict()
    else:
        payload = data.get("features") or {k:v for k,v in data.items() if k!="country"}
        if not payload:
            return jsonify({"error":"No features provided for country-level prediction"}), 400
        # Use internal test client to call /predict for the template
        with app.test_client() as c:
            resp = c.post("/predict", json=payload)
            return resp.get_json()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8080)))


# Register optional blueprints
try:
    from part3.api_extensions import bp as api_ext_bp
    app.register_blueprint(api_ext_bp)
except Exception:
    pass

try:
    from deployment.metrics import metrics_bp
    app.register_blueprint(metrics_bp)
except Exception:
    pass
