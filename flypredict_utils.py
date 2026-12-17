"""Shared constants and helpers for FlyPredict.

Used by the Streamlit app (app.py), the training script and the notebook so that
features are built in exactly the same way during training and prediction.
Contains no Streamlit code and no absolute paths.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# --- Domain data -------------------------------------------------------------
AIRPORTS = {
    "DEL": {"city": "Delhi", "lat": 28.5562, "lon": 77.1000},
    "BOM": {"city": "Mumbai", "lat": 19.0896, "lon": 72.8656},
    "BLR": {"city": "Bengaluru", "lat": 13.1986, "lon": 77.7066},
    "MAA": {"city": "Chennai", "lat": 12.9941, "lon": 80.1709},
    "HYD": {"city": "Hyderabad", "lat": 17.2403, "lon": 78.4294},
    "CCU": {"city": "Kolkata", "lat": 22.6547, "lon": 88.4467},
    "AMD": {"city": "Ahmedabad", "lat": 23.0772, "lon": 72.6347},
    "PNQ": {"city": "Pune", "lat": 18.5822, "lon": 73.9197},
    "GOI": {"city": "Goa", "lat": 15.3808, "lon": 73.8314},
    "COK": {"city": "Kochi", "lat": 10.1520, "lon": 76.4019},
    "JAI": {"city": "Jaipur", "lat": 26.8242, "lon": 75.8122},
    "LKO": {"city": "Lucknow", "lat": 26.7606, "lon": 80.8893},
    "GAU": {"city": "Guwahati", "lat": 26.1061, "lon": 91.5859},
    "PAT": {"city": "Patna", "lat": 25.5913, "lon": 85.0880},
}
# Fictional carriers: the bundled dataset is synthetic, so real airline names are avoided.
AIRLINES = ["Skyline Airways", "Indus Air", "Aurora Air", "Monsoon Jet", "Coastal Wings"]
WEATHER = ["Clear", "Haze", "Fog", "Rain", "Thunderstorm"]

# --- Model feature definitions ----------------------------------------------
CATEGORICAL_FEATURES = ["airline", "origin", "destination", "weather"]
NUMERIC_FEATURES = [
    "distance_km", "dep_hour_sin", "dep_hour_cos", "day_of_week", "month",
    "is_weekend", "is_peak_period", "inbound_delay_min",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
DELAY_THRESHOLD_MIN = 15  # a flight counts as "delayed" at 15+ minutes late


def haversine_km(a: str, b: str) -> float:
    """Great-circle distance between two airport codes, in km."""
    la1, lo1 = math.radians(AIRPORTS[a]["lat"]), math.radians(AIRPORTS[a]["lon"])
    la2, lo2 = math.radians(AIRPORTS[b]["lat"]), math.radians(AIRPORTS[b]["lon"])
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def is_peak_period(month: int, day: int) -> int:
    """1 for festive / holiday travel windows, else 0."""
    md = (month, day)
    windows = [((12, 20), (12, 31)), ((1, 1), (1, 2)), ((10, 15), (11, 5)),
               ((5, 15), (6, 15)), ((8, 12), (8, 17))]
    return int(any(lo <= md <= hi for lo, hi in windows))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model-ready columns from raw flight columns."""
    out = df.copy()
    angle = 2 * np.pi * out["scheduled_dep_hour"].astype(float) / 24.0
    out["dep_hour_sin"] = np.sin(angle)
    out["dep_hour_cos"] = np.cos(angle)
    return out


def build_single_flight(airline: str, origin: str, destination: str, hour: int,
                        travel_date: date, weather: str, inbound_delay: int) -> pd.DataFrame:
    """One-row DataFrame, in the same raw schema as data/flights.csv, with features added."""
    row = {
        "airline": airline, "origin": origin, "destination": destination,
        "distance_km": round(haversine_km(origin, destination), 1),
        "scheduled_dep_hour": int(hour),
        "day_of_week": travel_date.weekday(),
        "month": travel_date.month,
        "is_weekend": int(travel_date.weekday() >= 5),
        "is_peak_period": is_peak_period(travel_date.month, travel_date.day),
        "weather": weather,
        "inbound_delay_min": int(inbound_delay),
    }
    return add_features(pd.DataFrame([row]))
