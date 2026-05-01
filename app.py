"""
CardioPredict AI — Flask REST API
Deploy on Render:  gunicorn -w 2 -b 0.0.0.0:$PORT app:app --timeout 120
"""
import traceback
from datetime import datetime, timezone

from flask      import Flask, jsonify, request
from flask_cors import CORS

from predict import run_inference, get_metrics

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Pre-load model on startup
try:
    _metrics     = get_metrics()
    _model_ready = True
    print(f"[CardioPredict] ✓ Model loaded  "
          f"acc={_metrics['test_metrics'].get('accuracy',0)*100:.1f}%  "
          f"auc={_metrics['test_metrics'].get('auc',0)*100:.1f}%")
except Exception as e:
    _model_ready = False
    _metrics     = {}
    print(f"[CardioPredict] ✗ Model NOT loaded: {e}")
    print("[CardioPredict]   → Upload artifacts/model_bundle.joblib to Render")


def _err(msg, code=400):
    return jsonify({"error": msg, "status": code}), code


def _validate(data: dict):
    for f in ["age", "sbp", "totalCholesterol"]:
        if data.get(f) is None:
            return f"Missing required field: '{f}'"
    try:
        if not (1 <= int(data["age"]) <= 110):
            return "age must be 1–110"
        if not (50 <= int(data["sbp"]) <= 250):
            return "sbp (systolic blood pressure) must be 50–250"
        if not (50 <= int(data["totalCholesterol"]) <= 600):
            return "totalCholesterol must be 50–600"
    except (ValueError, TypeError) as e:
        return f"Invalid numeric value: {e}"
    return None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":        "ok" if _model_ready else "degraded",
        "model_ready":   _model_ready,
        "model_version": "1.0.0",
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "test_metrics":  _metrics.get("test_metrics", {}),
    })


@app.route("/api/model-info", methods=["GET"])
def model_info():
    if not _model_ready:
        return _err("Model not loaded. Upload model_bundle.joblib to artifacts/.", 503)
    return jsonify({
        "model_version":  "1.0.0",
        "model_name":     _metrics.get("model_name", "ensemble"),
        "n_features":     _metrics.get("feature_count", 0),
        "feature_names":  _metrics.get("feature_names", []),
        "test_metrics":   _metrics.get("test_metrics", {}),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if not _model_ready:
        return _err("Model not loaded. Upload model_bundle.joblib to artifacts/.", 503)

    data = request.get_json(silent=True)
    if not data:
        return _err("Request body must be valid JSON with Content-Type: application/json")

    err = _validate(data)
    if err:
        return _err(err, 422)

    try:
        result = run_inference(data)
        return jsonify(result), 200
    except Exception as e:
        traceback.print_exc()
        return _err(f"Inference error: {e}", 500)


@app.errorhandler(404)
def not_found(_):    return _err("Endpoint not found", 404)

@app.errorhandler(405)
def method_not(_):   return _err("Method not allowed", 405)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
