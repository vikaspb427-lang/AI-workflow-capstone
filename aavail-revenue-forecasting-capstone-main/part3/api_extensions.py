"""
api_extensions.py - helpers to add train and logfile endpoints to the Flask app.
Expect the app to import these functions and register them.
"""
import os, json
from flask import current_app, Blueprint, request, jsonify, send_file
from time import time
import joblib

bp = Blueprint("api_ext", __name__)

@bp.route("/train", methods=["POST"])
def train_model_endpoint():
    # expects JSON body with fields: data_csv, target_col
    body = request.get_json(force=True)
    data_csv = body.get("data_csv")
    target = body.get("target_col")
    if not data_csv or not target:
        return jsonify({"error":"data_csv and target_col required"}), 400
    # quick training using existing part2.model_train train_models function
    try:
        from part2.model_train import train_models
        import pandas as pd
        df = pd.read_csv(data_csv)
        y = df[target]
        X = df.drop(columns=[target])
        baseline_path, candidate_path = train_models(X, y, out_dir="models")
        # for convenience, copy candidate to best_model.joblib
        joblib.copy = joblib.dump  # safe-guard if joblib lacks copy; we'll simply load and dump
        candidate = joblib.load(candidate_path)
        joblib.dump(candidate, os.getenv("MODEL_PATH", "models/best_model.joblib"))
        return jsonify({"status":"trained", "baseline": baseline_path, "candidate": candidate_path})
    except Exception as e:
        return jsonify({"error":"training failed", "details": str(e)}), 500

@bp.route("/logfile", methods=["GET"])
def get_logfile():
    log_path = os.getenv("LOG_PATH", "logs/predictions.log")
    if not os.path.exists(log_path):
        return jsonify({"error":"log file not found"}), 404
    return send_file(log_path, mimetype="text/plain", as_attachment=False)
