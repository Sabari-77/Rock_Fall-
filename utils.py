import os
import json
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

MODEL_PATH = 'model/trained_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
METRICS_PATH = 'model/metrics.json'

FEATURE_COLS = [
    'rainfall_intensity',
    'slope_angle',
    'soil_moisture',
    'temperature',
    'seismic_magnitude',
    'rock_type',
    'deformation_rate'
]

ROCK_TYPE_NAMES = {
    0: 'Granite (Hard Rock)',
    1: 'Sandstone (Medium)',
    2: 'Shale (Soft)',
    3: 'Clay-rich Soil',
    4: 'Loose Overburden'
}

_model = None
_scaler = None
_metrics = None


def load_model():
    global _model, _scaler, _metrics
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
        with open(METRICS_PATH, 'r') as f:
            _metrics = json.load(f)
    return _model, _scaler, _metrics


def reset_model_cache():
    global _model, _scaler, _metrics
    _model = None
    _scaler = None
    _metrics = None


def predict_risk(features):
    model, scaler, _ = load_model()

    feature_df = pd.DataFrame([{
        'rainfall_intensity': float(features['rainfall_intensity']),
        'slope_angle': float(features['slope_angle']),
        'soil_moisture': float(features['soil_moisture']),
        'temperature': float(features['temperature']),
        'seismic_magnitude': float(features['seismic_magnitude']),
        'rock_type': int(features['rock_type']),
        'deformation_rate': float(features['deformation_rate'])
    }], columns=FEATURE_COLS)

    scaled_features = scaler.transform(feature_df)
    prediction = str(model.predict(scaled_features)[0])
    probabilities_raw = model.predict_proba(scaled_features)[0]

    # Map probabilities dynamically by model.classes_ (alphabetical in sklearn)
    prob_map = {str(cls): float(prob) for cls, prob in zip(model.classes_, probabilities_raw)}
    probabilities = {
        'Low': prob_map.get('Low', 0.0),
        'Moderate': prob_map.get('Moderate', 0.0),
        'High': prob_map.get('High', 0.0)
    }

    return generate_risk_report(prediction, probabilities, features)


def detect_edges(img_array):
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    edge_x = ndimage.convolve(img_array.astype(float), sobel_x)
    edge_y = ndimage.convolve(img_array.astype(float), sobel_y)

    edges = np.sqrt(edge_x**2 + edge_y**2)
    max_val = edges.max()
    if max_val > 0:
        edges = (edges / max_val * 255).astype(np.uint8)
    else:
        edges = edges.astype(np.uint8)
    return edges


def analyze_image(image_path):
    """Deterministically estimate geotechnical indicators from a slope site image."""
    try:
        img = Image.open(image_path).convert('L').resize((200, 200))
        img_array = np.array(img, dtype=float)

        edges = detect_edges(img_array)
        edge_density = float(np.mean(edges) / 255.0)
        texture_variance = float(np.var(img_array) / 10000.0)

        gradient_y = np.gradient(img_array, axis=0)
        slope_estimate = float(np.mean(np.abs(gradient_y)) * 2.0)

        dark_ratio = float(np.sum(img_array < 100) / img_array.size)
        brightness_mean = float(np.mean(img_array) / 255.0)

        estimated_features = {
            'rainfall_intensity': round(min(max(edge_density * 95.0 + dark_ratio * 25.0, 5.0), 100.0), 1),
            'slope_angle': round(min(max(slope_estimate * 2.4 + 22.0, 15.0), 85.0), 1),
            'soil_moisture': round(min(max(dark_ratio * 70.0 + (1.0 - brightness_mean) * 20.0 + 15.0, 10.0), 90.0), 1),
            'temperature': 25.0,
            'seismic_magnitude': round(min(max(texture_variance * 3.5, 0.2), 6.0), 1),
            'rock_type': min(int(dark_ratio * 5), 4),
            'deformation_rate': round(min(max(edge_density * 48.0, 1.0), 50.0), 1)
        }
        return estimated_features
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return None


def generate_risk_report(risk_level, probabilities, features):
    slope_nature_map = {
        'Low': 'Stable',
        'Moderate': 'Semi-Unstable',
        'High': 'Critical'
    }

    danger_distance_map = {
        'Low': '> 500 meters',
        'Moderate': '100-500 meters',
        'High': '< 100 meters'
    }

    timeframe_map = {
        'Low': '30-60 days for preventive maintenance',
        'Moderate': '7-14 days for corrective action',
        'High': 'Immediate action required (0-3 days)'
    }

    slope_angle = float(features.get('slope_angle', 0))
    soil_moisture = float(features.get('soil_moisture', 0))
    rainfall = float(features.get('rainfall_intensity', 0))
    deformation = float(features.get('deformation_rate', 0))
    seismic = float(features.get('seismic_magnitude', 0))
    rock_idx = int(features.get('rock_type', 0))

    explanations = {
        'Low': (
            f"Based on the analyzed parameters, the rockfall risk is LOW. "
            f"The slope angle of {slope_angle:.1f}° combined with soil moisture ({soil_moisture:.1f}%) "
            f"and minimal seismic vibration ({seismic:.1f}) indicate stable conditions. "
            f"Surface deformation ({deformation:.1f} mm/day) is within safe operational limits."
        ),
        'Moderate': (
            f"The analysis indicates MODERATE rockfall risk. "
            f"A slope angle of {slope_angle:.1f}° paired with rainfall intensity ({rainfall:.1f} mm/hour) "
            f"and soil moisture ({soil_moisture:.1f}%) suggests developing instability. "
            f"Surface deformation of {deformation:.1f} mm/day requires scheduled engineering attention."
        ),
        'High': (
            f"CRITICAL ALERT: HIGH rockfall risk detected! "
            f"The steep slope angle ({slope_angle:.1f}°), elevated soil moisture ({soil_moisture:.1f}%), "
            f"seismic vibration ({seismic:.1f}), and deformation rate ({deformation:.1f} mm/day) "
            f"indicate imminent failure risk. Evacuate the danger zone immediately."
        )
    }

    solutions = {
        'Low': [
            "Maintain regular weekly slope visual inspection schedule",
            "Continue routine surface & bench drainage maintenance",
            "Log minor surface weathering changes in site register",
            "Schedule next comprehensive geotechnical audit in 60 days"
        ],
        'Moderate': [
            "Increase monitoring frequency to daily slope & crack checks",
            "Install trench/horizontal drainage pipes if rainfall persists",
            "Place high-visibility warning signage in active haul zones",
            "Verify clear emergency evacuation routes and muster points",
            "Consider rock-bolting or wire-mesh reinforcement on loose faces"
        ],
        'High': [
            "EVACUATE all personnel and machinery from the danger zone immediately",
            "Establish physical exclusion barriers at minimum 100m safe distance",
            "Deploy geotechnical emergency response & slope radar team",
            "Install continuous real-time extensometer / prism sensors",
            "Contact mine safety authorities and DGMS emergency response",
            "Initiate controlled scaling or emergency slope stabilization"
        ]
    }

    awareness = {
        'Low': "Current conditions are stable, but remain vigilant for sudden monsoon squalls or blasting vibrations that could alter slope equilibrium.",
        'Moderate': "Conditions may deteriorate rapidly during heavy rainfall or seismic events. Keep emergency radios charged and review evacuation routes daily.",
        'High': "Life-threatening hazard zone. Do not enter under any circumstances until cleared in writing by the Chief Safety & Geotechnical Officer."
    }

    precautions = {
        'Low': [
            "Wear mandatory mine PPE (helmet, high-vis vest, safety boots) near benches",
            "Report any unusual cracking sounds or pebble roll-downs immediately",
            "Attend weekly toolbox safety briefings"
        ],
        'Moderate': [
            "Maintain safe stand-off distance from highwall toes and crest edges",
            "Keep two-way communication devices charged and active",
            "Suspend non-essential work below overhangs during rainfall",
            "Assign a dedicated spotter when operating heavy excavators near slopes"
        ],
        'High': [
            "Do NOT approach the affected slope face or debris runout path",
            "Follow all instructions from mine rescue and safety personnel",
            "Keep emergency helpline numbers on speed dial (1078 / 1800-180-6060)",
            "Account for all shift workers at designated safe muster points",
            "Await formal structural stability clearance before resuming operations"
        ]
    }

    return {
        'risk_level': risk_level,
        'slope_nature': slope_nature_map.get(risk_level, 'Unknown'),
        'danger_distance': danger_distance_map.get(risk_level, 'N/A'),
        'explanation': explanations.get(risk_level, ''),
        'solutions': solutions.get(risk_level, []),
        'awareness': awareness.get(risk_level, ''),
        'precautions': precautions.get(risk_level, []),
        'timeframe': timeframe_map.get(risk_level, ''),
        'probabilities': probabilities,
        'extracted_features': {
            'rainfall_intensity': rainfall,
            'slope_angle': slope_angle,
            'soil_moisture': soil_moisture,
            'temperature': float(features.get('temperature', 25.0)),
            'seismic_magnitude': seismic,
            'rock_type_label': ROCK_TYPE_NAMES.get(rock_idx, 'Unknown'),
            'deformation_rate': deformation
        },
        'timestamp': datetime.now().isoformat()
    }


def get_model_metrics():
    _, _, metrics = load_model()
    return metrics


INDIA_MINES = [
    {"name": "Jharia Coal Mine", "lat": 23.7401, "lng": 86.4252, "risk": "High", "state": "Jharkhand"},
    {"name": "Korba Coal Mine", "lat": 22.3595, "lng": 82.7501, "risk": "Moderate", "state": "Chhattisgarh"},
    {"name": "Singrauli Coal Mine", "lat": 24.1990, "lng": 82.6789, "risk": "High", "state": "Madhya Pradesh"},
    {"name": "Talcher Coal Mine", "lat": 20.9517, "lng": 85.2371, "risk": "Low", "state": "Odisha"},
    {"name": "Neyveli Lignite Mine", "lat": 11.5975, "lng": 79.4861, "risk": "Low", "state": "Tamil Nadu"},
    {"name": "Rajmahal Coal Mine", "lat": 25.0544, "lng": 87.8389, "risk": "Moderate", "state": "Jharkhand"},
    {"name": "Bellary Iron Ore Mine", "lat": 15.1394, "lng": 76.9214, "risk": "Moderate", "state": "Karnataka"},
    {"name": "Bailadila Iron Ore Mine", "lat": 18.6821, "lng": 81.2418, "risk": "High", "state": "Chhattisgarh"},
    {"name": "Khetri Copper Mine", "lat": 28.0119, "lng": 75.8028, "risk": "Low", "state": "Rajasthan"},
    {"name": "Sukinda Chromite Mine", "lat": 21.0577, "lng": 85.9336, "risk": "Moderate", "state": "Odisha"}
]

TOP_10_PRONE_REGIONS = [
    {"region": "Jharia-Dhanbad Belt", "state": "Jharkhand", "risk_factors": "Underground fires, subsidence, steep overburden"},
    {"region": "Singrauli Basin", "state": "MP/UP Border", "risk_factors": "Deep excavation, weak rock strata"},
    {"region": "Bailadila Range", "state": "Chhattisgarh", "risk_factors": "High altitude, monsoon erosion"},
    {"region": "Western Ghats Mining Zone", "state": "Goa/Karnataka", "risk_factors": "Steep terrain, heavy rainfall"},
    {"region": "Bellary-Hospet Belt", "state": "Karnataka", "risk_factors": "Open-pit exposure, loose overburden"},
    {"region": "Sukinda Valley", "state": "Odisha", "risk_factors": "Chromite dust, slope instability"},
    {"region": "Rajmahal Hills", "state": "Jharkhand", "risk_factors": "Seismic activity, weathered rocks"},
    {"region": "Korba Coalfield", "state": "Chhattisgarh", "risk_factors": "Water seepage, slope failure"},
    {"region": "Meghalaya Limestone Belt", "state": "Meghalaya", "risk_factors": "Rat-hole mining legacy, cave-ins"},
    {"region": "Cuddapah Basin", "state": "Andhra Pradesh", "risk_factors": "Deep quarry benches, fault zones"}
]


def get_mines_data():
    return INDIA_MINES


def get_prone_regions():
    return TOP_10_PRONE_REGIONS


CHATBOT_RESPONSES = {
    "risk": [
        "Rockfall risk depends heavily on slope angle (>55°), seismic tremors, surface deformation (>20 mm/day), and heavy rainfall saturation. Use the Prediction page sliders or quick presets to test any scenario.",
        "You can view all past risk assessments and active high-risk alerts directly on your Dashboard or export full logs in Reports."
    ],
    "prevention": [
        "Key rockfall prevention measures:\n1. Bench & slope angle optimization\n2. Sub-surface and crest drainage channels\n3. Rock bolting, shotcrete & high-tensile wire mesh\n4. Catch fences / exclusion berms at bench toes\n5. Real-time prism/radar deformation monitoring",
        "Preventive actions scale by risk: Low = routine visual & drainage checks; Moderate = daily inspections & bench reinforcement; High = immediate evacuation and >100m barrier zone."
    ],
    "emergency": [
        "Emergency Helplines (India):\n- National Disaster Response (NDMA): 1078\n- Mining Emergency Helpline: 1800-180-6060\n- Police: 100 | Ambulance: 108 | Fire: 101",
        "In a high-risk rockfall alert, evacuate personnel immediately beyond the 100m exclusion zone and call 1078 or site rescue control."
    ],
    "statistics": [
        "Open-pit mines in India see roughly 60% of slope-failure incidents during the monsoon window (June-September) due to pore-water pressure build-up.",
        "Continuous slope deformation tracking combined with early drainage intervention reduces rockfall hazards by over 70%."
    ],
    "monsoon": [
        "Monsoon Safety Protocol: Clear crest catch-drains before heavy rain, monitor soil moisture (>65% raises risk sharply), and halt undercutting operations during >30 mm/hr rainfall."
    ],
    "image": [
        "In Image Analysis mode, upload a clear daylight photograph of the slope face. Our edge-detection & gradient engine estimates crack density, steepness, and moisture darkness automatically."
    ],
    "help": [
        "I can help you with:\n- Geotechnical risk factors (slope, rain, seismic)\n- Prevention & reinforcement methods\n- Monsoon safety protocols\n- Emergency helplines\n- Image analysis tips\n\nTry clicking one of the quick buttons or ask any question!"
    ],
    "default": [
        "I'm your AI Rockfall Safety Assistant. Ask me about 'risk factors', 'prevention', 'monsoon safety', 'image analysis', 'statistics', or 'emergency contacts'."
    ]
}


def get_chatbot_response(message):
    message_lower = (message or '').lower()

    if any(word in message_lower for word in ['monsoon', 'rain', 'water', 'moisture']):
        return str(np.random.choice(CHATBOT_RESPONSES['monsoon']))
    elif any(word in message_lower for word in ['image', 'photo', 'upload', 'camera', 'picture']):
        return str(np.random.choice(CHATBOT_RESPONSES['image']))
    elif any(word in message_lower for word in ['risk', 'danger', 'safe', 'hazard', 'factor', 'slope', 'seismic']):
        return str(np.random.choice(CHATBOT_RESPONSES['risk']))
    elif any(word in message_lower for word in ['prevent', 'tip', 'solution', 'measure', 'protect', 'mesh', 'bolt']):
        return str(np.random.choice(CHATBOT_RESPONSES['prevention']))
    elif any(word in message_lower for word in ['emergency', 'contact', 'call', 'phone', 'helpline']):
        return str(np.random.choice(CHATBOT_RESPONSES['emergency']))
    elif any(word in message_lower for word in ['statistic', 'data', 'history', 'trend', 'year']):
        return str(np.random.choice(CHATBOT_RESPONSES['statistics']))
    elif any(word in message_lower for word in ['hello', 'hi', 'hey', 'help', 'what can']):
        return str(np.random.choice(CHATBOT_RESPONSES['help']))
    else:
        return str(np.random.choice(CHATBOT_RESPONSES['default']))
