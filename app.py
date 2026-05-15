import traceback
from datetime import datetime, timezone
from flask import Flask, jsonify, request
from flask_cors import CORS
from predict import run_inference, get_metrics

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

try:
    _metrics     = get_metrics()
    _model_ready = True
    acc = _metrics['test_metrics'].get('accuracy', 0)
    print(f"[CardioPredict] ✓ Model loaded  "
          f"file={_metrics.get('model_file','?')}  acc={acc*100:.1f}%")
except Exception as e:
    _model_ready = False
    _metrics     = {}
    print(f"[CardioPredict] ✗ Model NOT loaded: {e}")

def _err(msg, code=400):
    return jsonify({'error': msg, 'status': code}), code

@app.route('/', methods=['GET'])
def root():
    return jsonify({
        'name': 'CardioPredict AI',
        'version': '3.0.0',
        'model_ready': _model_ready,
        'accuracy': _metrics.get('test_metrics', {}).get('accuracy', 0),
        'endpoints': ['/api/health', '/api/predict', '/api/model-info'],
    })

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status':      'ok' if _model_ready else 'degraded',
        'model_ready': _model_ready,
        'timestamp':   datetime.now(timezone.utc).isoformat(),
        'test_metrics': _metrics.get('test_metrics', {}),
    })

@app.route('/api/model-info', methods=['GET'])
def model_info():
    if not _model_ready:
        return _err('Model not loaded', 503)
    return jsonify({
        'model_name':    _metrics.get('model_name', 'Soft Voting Ensemble'),
        'model_file':    _metrics.get('model_file',  'unknown'),
        'n_features':    _metrics.get('feature_count', 0),
        'feature_names': _metrics.get('feature_names', []),
        'test_metrics':  _metrics.get('test_metrics', {}),
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if not _model_ready:
        return _err('Model not loaded — check Render logs', 503)
    data = request.get_json(silent=True)
    if not data:
        return _err('Request body must be JSON')
    if data.get('age') is None:
        return _err("Missing required field: 'age'", 422)
    try:
        return jsonify(run_inference(data)), 200
    except Exception as e:
        traceback.print_exc()
        return _err(f'Inference error: {e}', 500)

@app.errorhandler(404)
def not_found(_):
    return jsonify({'error': 'Endpoint not found',
                    'available': ['/', '/api/health', '/api/predict']}), 404

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
