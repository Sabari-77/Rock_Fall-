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
MODEL_VERSION = 3

FEATURE_COLS = [
    'rainfall_intensity',
    'slope_angle',
    'soil_moisture',
    'temperature',
    'seismic_magnitude',
    'rock_type',
    'deformation_rate'
]

# 6 geotechnical strata types matching Rockfall-Predictor
ROCK_SOIL_TYPES = {
    'granite': 0,
    'limestone': 1,
    'sandstone': 2,
    'shale': 3,
    'clay': 4,
    'loose_soil': 5
}

ROCK_SOIL_NAMES = {
    0: 'Granite (Hard Rock)',
    1: 'Limestone (Carbonate)',
    2: 'Sandstone (Medium)',
    3: 'Shale (Soft)',
    4: 'Clay-Rich Soil',
    5: 'Loose Overburden / Soil'
}


def generate_synthetic_data(n_samples=2000):
    np.random.seed(42)

    data = {
        'rainfall_intensity': np.random.uniform(0, 150, n_samples),
        'slope_angle': np.random.uniform(10, 85, n_samples),
        'soil_moisture': np.random.uniform(10, 95, n_samples),
        'temperature': np.random.uniform(-10, 45, n_samples),
        'seismic_magnitude': np.random.uniform(0, 7, n_samples),
        'rock_type': np.random.randint(0, 6, n_samples),
        'deformation_rate': np.random.uniform(0, 60, n_samples),
    }

    df = pd.DataFrame(data)

    # Calibrated 0-100 geotechnical risk score across 6 strata & 7 parameters
    risk_score = (
        (np.clip(df['rainfall_intensity'], 0, 150) / 150.0) * 18.0 +
        (np.clip(df['slope_angle'] - 10.0, 0, 75) / 75.0) * 20.0 +
        (np.clip(df['soil_moisture'] - 10.0, 0, 85) / 85.0) * 14.0 +
        (np.clip(df['seismic_magnitude'], 0, 7) / 7.0) * 24.0 +
        (np.clip(df['deformation_rate'], 0, 60) / 60.0) * 18.0 +
        (df['rock_type'] / 5.0) * 11.0 +
        (np.abs(df['temperature'] - 20.0) / 30.0) * 2.5
    )

    noise = np.random.normal(0, 3.0, n_samples)
    risk_score += noise

    conditions = [
        risk_score < 42,
        (risk_score >= 42) & (risk_score < 62),
        risk_score >= 62
    ]
    choices = ['Low', 'Moderate', 'High']
    df['risk_level'] = np.select(conditions, choices, default='Moderate')

    os.makedirs('data', exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated calibrated synthetic dataset with {n_samples} samples")
    return df


def train_model(force_regenerate=False):
    if force_regenerate or not os.path.exists(DATA_PATH):
        print("Generating calibrated geotechnical dataset...")
        df = generate_synthetic_data()
    else:
        df = pd.read_csv(DATA_PATH)
        if not set(FEATURE_COLS).issubset(df.columns):
            df = generate_synthetic_data()
        else:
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

    print("Training RandomForestClassifier (200 estimators)...")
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

    print(f"Model trained successfully! Test accuracy: {accuracy:.4f}")
    return model, scaler, metrics


if __name__ == '__main__':
    train_model(force_regenerate=True)
