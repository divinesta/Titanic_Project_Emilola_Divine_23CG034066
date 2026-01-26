"""
Titanic Survival Prediction System - Flask Web Application
Part B - Web GUI Application

This application loads a trained machine learning model and provides
a web interface for predicting Titanic passenger survival.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model and preprocessing artifacts
MODEL_PATH = os.path.join('model', 'titanic_survival_model.pkl')
SCALER_PATH = os.path.join('model', 'scaler.pkl')
LE_EMBARKED_PATH = os.path.join('model', 'label_encoder_embarked.pkl')
FEATURE_NAMES_PATH = os.path.join('model', 'feature_names.pkl')

# Global variables to store loaded artifacts
model = None
scaler = None
le_embarked = None
feature_names = None


def load_model_artifacts():
    """Load all model artifacts at startup"""
    global model, scaler, le_embarked, feature_names

    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        le_embarked = joblib.load(LE_EMBARKED_PATH)
        feature_names = joblib.load(FEATURE_NAMES_PATH)
        print("✓ All model artifacts loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
        return False


# Load model when app starts
load_model_artifacts()


@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        pclass = int(request.form.get('pclass'))
        sex = request.form.get('sex')
        age = float(request.form.get('age'))
        fare = float(request.form.get('fare'))
        embarked = request.form.get('embarked')

        # Validate inputs
        if pclass not in [1, 2, 3]:
            return jsonify({'error': 'Invalid passenger class'}), 400

        if age < 0 or age > 120:
            return jsonify({'error': 'Invalid age'}), 400

        if fare < 0:
            return jsonify({'error': 'Invalid fare'}), 400

        # Encode sex (male=1, female=0)
        sex_encoded = 1 if sex.lower() == 'male' else 0

        # Encode embarked using the loaded label encoder
        embarked_mapping = {'C': 0, 'Q': 1, 'S': 2}
        embarked_encoded = embarked_mapping.get(embarked.upper(), 2)

        # Create feature array in the correct order
        # Order: Pclass, Sex, Age, Fare, Embarked
        features = np.array(
            [[pclass, sex_encoded, age, fare, embarked_encoded]])

        # Scale the features
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]

        # Prepare response
        result = {
            'prediction': int(prediction),
            'prediction_text': 'Survived' if prediction == 1 else 'Did Not Survive',
            'confidence': {
                'not_survive': round(float(prediction_proba[0]) * 100, 2),
                'survive': round(float(prediction_proba[1]) * 100, 2)
            },
            'passenger_details': {
                'class': pclass,
                'sex': sex.capitalize(),
                'age': age,
                'fare': fare,
                'embarked': embarked.upper()
            }
        }

        return jsonify(result)

    except ValueError as ve:
        return jsonify({'error': f'Invalid input: {str(ve)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    if model is not None and scaler is not None:
        return jsonify({'status': 'healthy', 'model_loaded': True}), 200
    else:
        return jsonify({'status': 'unhealthy', 'model_loaded': False}), 500


if __name__ == '__main__':
    # Run the Flask app
    # For deployment, set debug=False
    app.run(debug=True, host='0.0.0.0', port=5000)
