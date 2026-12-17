from datetime import date
from pathlib import Path
import json
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flypredict_utils import AIRPORTS, AIRLINES, WEATHER, ALL_FEATURES, build_single_flight

BASE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder='web', static_url_path='')
PRE = joblib.load(BASE / 'models' / 'preprocessing_pipeline.pkl')
BUNDLE = joblib.load(BASE / 'models' / 'flight_model.pkl')
ANALYTICS = BASE / 'data' / 'analytics'

def csv(name):
    return pd.read_csv(ANALYTICS / name).to_dict(orient='records')

@app.get('/')
def home():
    return send_from_directory(BASE / 'web', 'index.html')

@app.get('/api/dashboard')
def dashboard():
    kpis = json.loads((ANALYTICS / 'kpis.json').read_text(encoding='utf-8'))
    return jsonify({'kpis': kpis, 'airlines': csv('by_airline.csv'), 'months': csv('by_month.csv'),
                    'hours': csv('by_hour.csv'), 'weather': csv('by_weather.csv'),
                    'origins': csv('by_origin.csv'), 'metrics': json.loads((ANALYTICS / 'model_metrics.json').read_text(encoding='utf-8')),
                    'airports': AIRPORTS, 'airlines_list': AIRLINES, 'weather_list': WEATHER})

@app.post('/api/predict')
def predict():
    d = request.get_json(force=True)
    origin, dest = d['origin'], d['destination']
    if origin == dest:
        return jsonify({'error': 'Choose two different airports.'}), 400
    flight = build_single_flight(d['airline'], origin, dest, int(d['hour']), date.fromisoformat(d['travel_date']), d['weather'], int(d['inbound']))
    X = PRE.transform(flight[ALL_FEATURES])
    probability = float(BUNDLE['classifier'].predict_proba(X)[0, 1])
    minutes = max(0.0, float(BUNDLE['regressor'].predict(X)[0]))
    return jsonify({'probability': probability, 'minutes': minutes, 'distance': float(flight['distance_km'].iloc[0]),
                    'origin_city': AIRPORTS[origin]['city'], 'destination_city': AIRPORTS[dest]['city']})

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
