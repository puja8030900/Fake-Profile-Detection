from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import preprocess_single_profile, get_prediction_explanation, load_artifacts

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables
model = None
metadata = None

def load_model():
    """Load the trained model and metadata"""
    global model, metadata
    
    try:
        model = joblib.load('model/fake_detector.pkl')
        metadata = joblib.load('model/training_metadata.pkl')
        load_artifacts()  # Load preprocessing artifacts
        print("✅ Model loaded successfully!")
        print(f"   Model: {metadata['best_model']}")
        print(f"   Accuracy: {metadata['accuracy']:.2%}")
        print(f"   F1 Score: {metadata['f1_score']:.4f}")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

# Load model on startup
load_model()

@app.route('/')
def home():
    """API home endpoint"""
    return jsonify({
        'status': 'online',
        'message': 'Fake Social Media Profile Detection API',
        'version': '1.0.0',
        'model_info': {
            'model_type': metadata['best_model'] if metadata else 'Not loaded',
            'accuracy': f"{metadata['accuracy']:.2%}" if metadata else 'N/A',
            'f1_score': metadata['f1_score'] if metadata else 'N/A',
            'features_used': metadata['features_used'] if metadata else 0,
            'training_samples': metadata['training_samples'] if metadata else 0
        },
        'endpoints': {
            'GET /': 'API information',
            'POST /predict': 'Predict if profile is fake or genuine',
            'GET /health': 'Health check'
        }
    })

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'model_type': metadata['best_model'] if metadata else None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 503
        
        # Get JSON data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['followers', 'following', 'posts', 'bio_length', 'username_length', 'profile_pic']
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        # Validate data types and ranges
        try:
            data['followers'] = int(data['followers'])
            data['following'] = int(data['following'])
            data['posts'] = int(data['posts'])
            data['bio_length'] = int(data['bio_length'])
            data['username_length'] = int(data['username_length'])
        except ValueError:
            return jsonify({'error': 'Numeric fields must be valid numbers'}), 400
        
        # Validate ranges
        if data['followers'] < 0 or data['following'] < 0 or data['posts'] < 0:
            return jsonify({'error': 'Followers, following, and posts must be non-negative'}), 400
        
        if data['bio_length'] < 0 or data['username_length'] < 0:
            return jsonify({'error': 'Bio length and username length must be non-negative'}), 400
        
        # Preprocess input
        features = preprocess_single_profile(data)
        
        # Make prediction
        prediction = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        confidence = prediction_proba.max()
        
        # Get probabilities for both classes
        prob_fake = prediction_proba[1] if len(prediction_proba) > 1 else 0
        prob_genuine = prediction_proba[0] if len(prediction_proba) > 1 else 1 - prob_fake
        
        # Generate explanation
        explanation = get_prediction_explanation(features, prediction, confidence)
        
        # Prepare response
        result = {
            'prediction': int(prediction),
            'label': 'Fake' if prediction == 1 else 'Genuine',
            'confidence': float(confidence),
            'confidence_percentage': f"{confidence * 100:.1f}%",
            'probabilities': {
                'genuine': float(prob_genuine),
                'fake': float(prob_fake)
            },
            'explanation': explanation,
            'input_summary': {
                'followers': data['followers'],
                'following': data['following'],
                'posts': data['posts'],
                'bio_length': data['bio_length'],
                'username_length': data['username_length'],
                'profile_pic': 'Yes' if data['profile_pic'] == 'yes' else 'No'
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)