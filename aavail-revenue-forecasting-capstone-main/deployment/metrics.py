from flask import Blueprint, Response
import prometheus_client

REQUEST_COUNT = prometheus_client.Counter('pred_requests_total', 'Total prediction requests')
LATENCY = prometheus_client.Histogram('pred_latency_seconds', 'Prediction latency seconds')

metrics_bp = Blueprint('metrics', __name__)

@metrics_bp.route("/metrics")
def metrics():
    return Response(prometheus_client.generate_latest(), mimetype='text/plain')
