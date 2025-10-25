#!/usr/bin/env python3
"""
Traffic Prediction API for Web Deployment
Provides REST API endpoints for traffic prediction based on location and time
"""

from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import json
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Global variables for model and scalers
model = None
feature_scaler = None
target_scaler = None
model_metadata = None

def load_model_and_scalers():
    """Load the trained model and scalers"""
    global model, feature_scaler, target_scaler, model_metadata
    
    try:
        # Load model
        model = tf.keras.models.load_model('models/traffic_prediction_model.h5')
        
        # Load scalers
        feature_scaler = joblib.load('models/feature_scaler.pkl')
        target_scaler = joblib.load('models/target_scaler.pkl')
        
        # Load metadata
        with open('models/model_metadata.json', 'r') as f:
            model_metadata = json.load(f)
            
        print("✅ Model and scalers loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def preprocess_location_data(lat, lon, timestamp, additional_features=None):
    """Preprocess location-based data for prediction"""
    # Create base features similar to training data
    dt = pd.to_datetime(timestamp)
    
    # Time-based features
    hour = dt.hour
    dow = dt.dayofweek
    is_weekend = 1 if dow in [5, 6] else 0
    
    # Cyclical encodings
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    
    # Location-based features (normalized)
    # These would typically come from your location database
    lat_norm = (lat - 40.0) / 1.0  # Normalize around your area
    lon_norm = (lon - (-74.0)) / 1.0  # Normalize around your area
    
    # Create feature vector (matching training features)
    features = np.array([
        lat_norm, lon_norm,  # Location
        0, 0, 0,  # Vehicle_Count, Traffic_Speed_kmh, Road_Occupancy_% (to be predicted)
        0, 0, 0,  # Accident_Report, Sentiment_Score, Ride_Sharing_Demand
        0, 0, 0,  # Parking_Availability, Emission_Levels_g_km, Energy_Consumption_L_h
        hour, dow, is_weekend,  # Time features
        hour_sin, hour_cos,  # Cyclical features
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0  # Categorical encodings (dummy values)
    ])
    
    return features

def predict_traffic_for_location(lat, lon, timestamp, hours_ahead=1):
    """Predict traffic for a specific location and time"""
    try:
        # Preprocess the input
        features = preprocess_location_data(lat, lon, timestamp)
        
        # Create sequence (repeat the same features for sequence_length)
        sequence_length = model_metadata['sequence_length']
        sequence = np.tile(features, (sequence_length, 1))
        
        # Scale the sequence
        sequence_scaled = feature_scaler.transform(sequence)
        sequence_scaled = sequence_scaled.reshape(1, sequence_length, -1)
        
        # Make prediction
        pred_scaled = model.predict(sequence_scaled, verbose=0)
        pred_original = target_scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]
        
        # Ensure prediction is within reasonable bounds
        pred_original = max(0, min(100, pred_original))
        
        return {
            'prediction': float(pred_original),
            'confidence': 'medium',  # Could be enhanced with uncertainty estimation
            'timestamp': timestamp,
            'location': {'lat': lat, 'lon': lon}
        }
    except Exception as e:
        return {'error': str(e)}

@app.route('/')
def index():
    """Serve the main web interface"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for traffic prediction"""
    try:
        data = request.get_json()
        
        # Validate input
        required_fields = ['latitude', 'longitude', 'timestamp']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        lat = float(data['latitude'])
        lon = float(data['longitude'])
        timestamp = data['timestamp']
        
        # Validate coordinates
        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            return jsonify({'error': 'Invalid coordinates'}), 400
        
        # Make prediction
        result = predict_traffic_for_location(lat, lon, timestamp)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 500
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict_route', methods=['POST'])
def predict_route():
    """API endpoint for route-based traffic prediction"""
    try:
        data = request.get_json()
        
        if 'waypoints' not in data:
            return jsonify({'error': 'Missing waypoints'}), 400
        
        waypoints = data['waypoints']
        if len(waypoints) < 2:
            return jsonify({'error': 'At least 2 waypoints required'}), 400
        
        route_predictions = []
        
        for i, waypoint in enumerate(waypoints):
            if 'latitude' not in waypoint or 'longitude' not in waypoint:
                return jsonify({'error': f'Invalid waypoint {i}'}), 400
            
            # Calculate time for this waypoint (assuming 5 minutes between points)
            base_time = datetime.now()
            waypoint_time = base_time + timedelta(minutes=i * 5)
            
            result = predict_traffic_for_location(
                waypoint['latitude'], 
                waypoint['longitude'], 
                waypoint_time.isoformat()
            )
            
            if 'error' not in result:
                route_predictions.append({
                    'waypoint': i,
                    'location': waypoint,
                    'prediction': result['prediction'],
                    'timestamp': waypoint_time.isoformat()
                })
        
        # Calculate route summary
        if route_predictions:
            avg_traffic = np.mean([p['prediction'] for p in route_predictions])
            max_traffic = max([p['prediction'] for p in route_predictions])
            min_traffic = min([p['prediction'] for p in route_predictions])
            
            return jsonify({
                'route_predictions': route_predictions,
                'summary': {
                    'average_traffic': float(avg_traffic),
                    'max_traffic': float(max_traffic),
                    'min_traffic': float(min_traffic),
                    'total_waypoints': len(route_predictions)
                }
            })
        else:
            return jsonify({'error': 'No valid predictions'}), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_info', methods=['GET'])
def model_info():
    """Get model information and performance metrics"""
    if model_metadata is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify(model_metadata)

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    # Load model on startup
    if load_model_and_scalers():
        print("🚀 Starting Traffic Prediction API...")
        print("📊 Model loaded and ready for predictions!")
        print("🌐 API will be available at: http://localhost:5000")
        print("📱 Web interface at: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model. Please check model files.")
