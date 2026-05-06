from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess_single_profile, get_prediction_explanation, load_artifacts

app = Flask(__name__)
CORS(app)

model = None
metadata = None

def load_model():
    global model, metadata
    try:
        model = joblib.load('model/fake_detector.pkl')
        metadata = joblib.load('model/training_metadata.pkl')
        load_artifacts()
        print("[OK] Model loaded")
        return True
    except Exception as e:
        print(f"[ERROR] Model load failed: {e}")
        return False

load_model()

@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory('../frontend', filename)

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 503
    data = request.get_json()
    required = ['followers','following','posts','bio_length','username_length','profile_pic']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing: {missing}'}), 400
    try:
        features = preprocess_single_profile(data)
        pred = model.predict(features)[0]
        proba = model.predict_proba(features)[0]
        conf = float(proba.max())
        return jsonify({
            'prediction': int(pred),
            'label': 'Fake' if pred == 1 else 'Genuine',
            'confidence': conf,
            'confidence_percentage': f"{conf*100:.1f}%",
            'explanation': get_prediction_explanation(features, pred, conf)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)