import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import json

DATA_PATH = 'data/rockfall_data.csv'
MODEL_PATH = 'model/trained_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
METRICS_PATH = 'model/metrics.json'

def generate_synthetic_data(n_samples=1000):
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
    
    risk_score = (
        df['rainfall_intensity'] * 0.2 +
        df['slope_angle'] * 0.25 +
        df['soil_moisture'] * 0.15 +
        df['seismic_magnitude'] * 15 +
        df['deformation_rate'] * 0.3 +
        df['rock_type'] * 5 -
        np.abs(df['temperature'] - 20) * 0.1
    )
    
    noise = np.random.normal(0, 5, n_samples)
    risk_score += noise
    
    conditions = [
        risk_score < 35,
        (risk_score >= 35) & (risk_score < 55),
        risk_score >= 55
    ]
    choices = ['Low', 'Moderate', 'High']
    df['risk_level'] = np.select(conditions, choices, default='Moderate')
    
    os.makedirs('data', exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Generated synthetic dataset with {n_samples} samples")
    return df

def train_model():
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Generating synthetic data...")
        df = generate_synthetic_data()
    else:
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded existing dataset with {len(df)} samples")
    
    feature_cols = ['rainfall_intensity', 'slope_angle', 'soil_moisture', 
                    'temperature', 'seismic_magnitude', 'rock_type', 'deformation_rate']
    
    X = df[feature_cols]
    y = df['risk_level']
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=5,
        criterion='gini',
        random_state=42,
        n_jobs=-1
    )
    
    print("Training RandomForest model...")
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=['Low', 'Moderate', 'High'])
    
    feature_importance = dict(zip(feature_cols, model.feature_importances_.tolist()))
    
    metrics = {
        'accuracy': float(accuracy),
        'confusion_matrix': conf_matrix.tolist(),
        'feature_importance': feature_importance,
        'labels': ['Low', 'Moderate', 'High']
    }
    
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Model trained successfully!")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")
    
    return model, scaler, metrics

if __name__ == '__main__':
    train_model()
