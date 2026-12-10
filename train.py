import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix

DATA_PATH = 'data/rockfall_data.csv'
MODEL_PATH = 'model/trained_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
METRICS_PATH = 'model/metrics.json'
MODEL_VERSION = 2

FEATURE_COLS = [
    'rainfall_intensity',
    'slope_angle',
    'soil_moisture',
    'temperature',
    'seismic_magnitude',
    'rock_type',
    'deformation_rate'
]


def generate_synthetic_data(n_samples=1500):
    np.random.seed(42)

    data = {
        'rainfall_intensity': np.random.uniform(0, 100, n_samples),
        'slope_angle': np.random.uniform(15, 85, n_samples),
        'soil_moisture': np.random.uniform(10, 90, n_samples),
        'temperature': np.random.uniform(-5, 45, n_samples),
        'seismic_magnitude': np.random.uniform(0, 6, n_samples),
        'rock_type': np.random.randint(0, 5, n_samples),
        'deformation_rate': np.random.uniform(0, 50, n_samples),
    }

    df = pd.DataFrame(data)

    # Normalized risk score calibrated on a 0-100 geotechnical scale:
    # - Slope angle (15-85 deg): up to ~20 pts
    # - Rainfall intensity (0-100 mm/h): up to ~18 pts
    # - Soil moisture (10-90%): up to ~14 pts
    # - Seismic magnitude (0-6): up to ~24 pts
    # - Deformation rate (0-50 mm/day): up to ~20 pts
    # - Rock type (0=Granite .. 4=Loose Overburden): up to ~10 pts
    # - Freeze-thaw / thermal stress penalty away from 20 C: up to ~2.5 pts
    risk_score = (
        (df['rainfall_intensity'] / 100.0) * 18.0 +
        ((df['slope_angle'] - 15.0) / 70.0) * 20.0 +
        ((df['soil_moisture'] - 10.0) / 80.0) * 14.0 +
        (df['seismic_magnitude'] / 6.0) * 24.0 +
        (df['deformation_rate'] / 50.0) * 20.0 +
        (df['rock_type'] / 4.0) * 10.0 +
        (np.abs(df['temperature'] - 20.0) / 25.0) * 2.5
    )

    noise = np.random.normal(0, 3.0, n_samples)
    risk_score += noise

    # Balanced thresholds so Low (~30%), Moderate (~40%), High (~30%)
    conditions = [
        risk_score < 44,
        (risk_score >= 44) & (risk_score < 62),
        risk_score >= 62
    ]
    choices = ['Low', 'Moderate', 'High']
    df['risk_level'] = np.select(conditions, choices, default='Moderate')

    os.makedirs('data', exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated balanced synthetic dataset with {n_samples} samples")
    return df


def train_model(force_regenerate=False):
    if force_regenerate or not os.path.exists(DATA_PATH):
        print("Generating calibrated geotechnical dataset...")
        df = generate_synthetic_data()
    else:
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded existing dataset with {len(df)} samples")

    X = df[FEATURE_COLS]
    y = df['risk_level']

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=3,
        criterion='gini',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    print("Training RandomForest model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=['Low', 'Moderate', 'High'])
    feature_importance = dict(zip(FEATURE_COLS, model.feature_importances_.tolist()))

    metrics = {
        'version': MODEL_VERSION,
        'accuracy': float(accuracy),
        'confusion_matrix': conf_matrix.tolist(),
        'feature_importance': feature_importance,
        'labels': ['Low', 'Moderate', 'High'],
        'samples': int(len(df))
    }

    os.makedirs('model', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"Model trained successfully! Accuracy: {accuracy:.4f}")
    return model, scaler, metrics


if __name__ == '__main__':
    train_model(force_regenerate=True)
