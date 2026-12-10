import os
import json
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from train import FEATURE_COLS, ROCK_SOIL_TYPES, ROCK_SOIL_NAMES

MODEL_PATH = 'model/trained_model.pkl'
SCALER_PATH = 'model/scaler.pkl'
METRICS_PATH = 'model/metrics.json'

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


def parse_rock_type(val):
    if isinstance(val, int):
        return max(0, min(val, 5))
    val_str = str(val).strip().lower()
    if val_str in ROCK_SOIL_TYPES:
        return ROCK_SOIL_TYPES[val_str]
    try:
        return max(0, min(int(val_str), 5))
    except ValueError:
        return 2


def validate_prediction_input(data):
    errors = []

    checks = [
        ('rainfall_intensity', 'Rainfall intensity', 0, 500, 'mm/hr'),
        ('slope_angle', 'Slope angle', 0, 90, 'degrees'),
        ('soil_moisture', 'Soil moisture', 0, 100, '%'),
        ('temperature', 'Temperature', -50, 60, '°C'),
        ('seismic_magnitude', 'Seismic magnitude', 0, 10, ''),
        ('deformation_rate', 'Surface deformation', 0, 100, 'mm/day'),
    ]

    for field, label, low, high, unit in checks:
        try:
            val = float(data.get(field, ''))
            if val < low or val > high:
                errors.append(f"{label} must be between {low} and {high} {unit}".strip())
        except (ValueError, TypeError):
            errors.append(f"Invalid {label.lower()} value")

    rock_val = str(data.get('rock_type', '')).strip().lower()
    if rock_val not in ROCK_SOIL_TYPES and rock_val not in {'0', '1', '2', '3', '4', '5'}:
        errors.append("Invalid rock/soil strata type selected")

    return errors


def predict_risk(features, analysis_notes=None, image_stats=None):
    model, scaler, _ = load_model()

    feature_df = pd.DataFrame([{
        'rainfall_intensity': float(features['rainfall_intensity']),
        'slope_angle': float(features['slope_angle']),
        'soil_moisture': float(features['soil_moisture']),
        'temperature': float(features['temperature']),
        'seismic_magnitude': float(features['seismic_magnitude']),
        'rock_type': parse_rock_type(features['rock_type']),
        'deformation_rate': float(features['deformation_rate'])
    }], columns=FEATURE_COLS)

    scaled_features = scaler.transform(feature_df)
    prediction = str(model.predict(scaled_features)[0])
    probabilities_raw = model.predict_proba(scaled_features)[0]

    # Map probabilities dynamically by model.classes_
    prob_map = {str(cls): float(prob) for cls, prob in zip(model.classes_, probabilities_raw)}
    probabilities = {
        'Low': prob_map.get('Low', 0.0),
        'Moderate': prob_map.get('Moderate', 0.0),
        'High': prob_map.get('High', 0.0)
    }

    return generate_risk_report(
        prediction,
        probabilities,
        features,
        analysis_notes=analysis_notes,
        image_stats=image_stats
    )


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
    """
    Deterministically analyze a slope site photograph combining:
    - RGB earth/moisture & Sobel edge/texture heuristics (analysis_notes + image_stats)
    - Estimated 7 geotechnical features for RandomForest classification
    """
    try:
        rgb_img = Image.open(image_path).convert('RGB').resize((240, 240))
        rgb_arr = np.array(rgb_img, dtype=float)

        r_mean = float(np.mean(rgb_arr[:, :, 0]))
        g_mean = float(np.mean(rgb_arr[:, :, 1]))
        b_mean = float(np.mean(rgb_arr[:, :, 2]))
        brightness = float(np.mean(rgb_arr))

        gray_arr = np.mean(rgb_arr, axis=2)
        sobel_edges = detect_edges(gray_arr)
        edge_density = float(np.mean(sobel_edges) / 255.0)
        raw_edge_intensity = float(np.abs(np.diff(gray_arr, axis=0)).mean() + np.abs(np.diff(gray_arr, axis=1)).mean())
        texture_variance = float(np.var(gray_arr))

        gradient_y = np.gradient(gray_arr, axis=0)
        slope_estimate = float(np.mean(np.abs(gradient_y)) * 2.0)
        dark_ratio = float(np.sum(gray_arr < 100) / gray_arr.size)

        brown_ratio = (r_mean > g_mean * 0.92) and (r_mean > b_mean * 1.12)
        gray_dominant = abs(r_mean - g_mean) < 28 and abs(g_mean - b_mean) < 28

        analysis_notes = []
        if brown_ratio:
            analysis_notes.append("Detected brown/earth mineral tones indicating exposed overburden or weathered soil.")
        if gray_dominant and brightness < 110:
            analysis_notes.append("Dark slate/gray shading suggests high surface moisture or steep overhang shadows.")
        if raw_edge_intensity > 24 or edge_density > 0.14:
            analysis_notes.append("Elevated Sobel fracture edge density indicates fissured, jointed, or irregular rock faces.")
        if texture_variance > 1800:
            analysis_notes.append("High terrain texture variance suggests loose debris, talus accumulation, or unstable strata.")
        if brightness < 85:
            analysis_notes.append("Low ambient surface brightness points to wet, overcast, or monsoon drainage conditions.")
        if not analysis_notes:
            analysis_notes.append("Uniform slope surface with low fracture density and stable visual lighting indicators.")

        # Estimate rock strata heuristically from tone/texture
        if brown_ratio and texture_variance > 2000:
            est_rock = 5  # Loose Overburden
        elif brown_ratio:
            est_rock = 4  # Clay-Rich Soil
        elif gray_dominant and edge_density > 0.14:
            est_rock = 3  # Shale (Soft)
        elif gray_dominant:
            est_rock = 1  # Limestone
        else:
            est_rock = 0  # Granite

        estimated_features = {
            'rainfall_intensity': round(min(max(edge_density * 140.0 + (1.0 - brightness / 255.0) * 55.0, 5.0), 140.0), 1),
            'slope_angle': round(min(max(slope_estimate * 2.3 + 22.0, 15.0), 82.0), 1),
            'soil_moisture': round(min(max(dark_ratio * 68.0 + (1.0 - brightness / 255.0) * 28.0 + 15.0, 12.0), 92.0), 1),
            'temperature': 24.0,
            'seismic_magnitude': round(min(max((texture_variance / 10000.0) * 4.5 + edge_density * 3.0, 0.3), 6.2), 1),
            'rock_type': est_rock,
            'deformation_rate': round(min(max(edge_density * 55.0 + (texture_variance / 10000.0) * 18.0, 1.5), 55.0), 1)
        }

        image_stats = {
            'brightness': round(brightness, 2),
            'edge_intensity': round(raw_edge_intensity, 2),
            'texture_variance': round(texture_variance, 2)
        }

        return {
            'features': estimated_features,
            'analysis_notes': analysis_notes,
            'image_stats': image_stats
        }
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return None


def generate_risk_report(risk_level, probabilities, features, analysis_notes=None, image_stats=None):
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
    rock_idx = parse_rock_type(features.get('rock_type', 0))

    explanations = {
        'Low': (
            f"Based on the analyzed parameters, the rockfall risk is LOW. "
            f"A slope angle of {slope_angle:.1f}° combined with soil moisture ({soil_moisture:.1f}%) "
            f"and low seismic vibration ({seismic:.1f}) indicate stable conditions. "
            f"Surface deformation ({deformation:.1f} mm/day) remains within safe limits."
        ),
        'Moderate': (
            f"The analysis indicates MODERATE rockfall risk. "
            f"Slope inclination ({slope_angle:.1f}°), rainfall ({rainfall:.1f} mm/hr), "
            f"and soil moisture ({soil_moisture:.1f}%) show elevated instability potential. "
            f"Surface deformation of {deformation:.1f} mm/day requires scheduled preventive reinforcement."
        ),
        'High': (
            f"CRITICAL ALERT: HIGH rockfall risk detected! "
            f"The combination of steep slope angle ({slope_angle:.1f}°), high saturation ({soil_moisture:.1f}%), "
            f"seismic vibration ({seismic:.1f}), and deformation rate ({deformation:.1f} mm/day) "
            f"indicates imminent failure risk. Evacuate the danger zone immediately."
        )
    }

    solutions = {
        'Low': [
            "Maintain regular weekly visual bench & slope monitoring",
            "Keep crest and bench surface drainage channels clear",
            "Document minor weathering changes in site register",
            "Schedule next geotechnical audit in 60 days"
        ],
        'Moderate': [
            "Increase monitoring frequency to daily crack & tilt checks",
            "Install trench or horizontal weep-hole drainage if rain persists",
            "Post high-visibility warning signage along haulage roads",
            "Verify clear emergency evacuation routes and muster points",
            "Install rock bolts, shotcrete, or wire-mesh reinforcement"
        ],
        'High': [
            "EVACUATE all personnel and machinery from the danger zone immediately",
            "Establish exclusion barriers at minimum 100m safe distance",
            "Deploy geotechnical emergency response & slope radar team",
            "Install continuous real-time extensometer / prism sensors",
            "Alert DGMS / Mining Emergency Control (1800-180-6060) & NDMA (1078)",
            "Initiate controlled scaling or emergency slope stabilization"
        ]
    }

    awareness = {
        'Low': "Conditions are currently stable, but stay alert during sudden cloudbursts or blasting vibrations.",
        'Moderate': "Slope stability may deteriorate rapidly during heavy rainfall or tremors. Keep emergency radios active.",
        'High': "Life-threatening hazard zone. Do not enter under any circumstances until cleared in writing by Safety Officials."
    }

    precautions = {
        'Low': [
            "Wear mandatory PPE (helmet, high-vis vest, boots) near benches",
            "Report any unusual rock noises or pebble falls immediately",
            "Attend weekly safety toolbox briefings"
        ],
        'Moderate': [
            "Maintain safe stand-off distance from highwall toes and crests",
            "Keep two-way communication devices charged and accessible",
            "Suspend non-essential work below overhangs during rainfall",
            "Assign a dedicated spotter when operating heavy machinery"
        ],
        'High': [
            "Do NOT approach the affected slope face or debris runout zone",
            "Follow all instructions from mine rescue and safety personnel",
            "Keep emergency helplines on speed dial (1078 / 1800-180-6060)",
            "Confirm headcount at designated safe muster points",
            "Await formal geotechnical clearance before resuming work"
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
        'analysis_notes': analysis_notes,
        'image_stats': image_stats,
        'extracted_features': {
            'rainfall_intensity': rainfall,
            'slope_angle': slope_angle,
            'soil_moisture': soil_moisture,
            'temperature': float(features.get('temperature', 24.0)),
            'seismic_magnitude': seismic,
            'rock_type_label': ROCK_SOIL_NAMES.get(rock_idx, 'Unknown'),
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
        "Rockfall risk increases sharply with slope angle (>55°), seismic tremors, surface deformation (>20 mm/day), and heavy rainfall saturation. Use the Predict page sliders or quick presets to test scenarios.",
        "You can inspect 30-day trends, live telemetry readings, and geo-tagged site locations right on your Dashboard."
    ],
    "prevention": [
        "Key rockfall prevention measures:\n1. Bench & slope angle optimization\n2. Sub-surface and crest drainage channels\n3. Rock bolting, shotcrete & high-tensile wire mesh\n4. Catch fences & exclusion berms at bench toes\n5. Real-time prism/radar deformation monitoring",
        "Preventive actions scale by risk: Low = weekly checks; Moderate = daily inspections & bench reinforcement; High = immediate evacuation beyond 100m."
    ],
    "emergency": [
        "Emergency Helplines (India):\n- National Disaster Response (NDMA): 1078\n- Mining Emergency Helpline: 1800-180-6060\n- Police: 100 | Ambulance: 108 | Fire: 101",
        "During a high-risk alert, evacuate personnel immediately beyond 100m and contact 1078 or 1800-180-6060."
    ],
    "statistics": [
        "Open-pit mines record ~60% of slope-failure events during the monsoon season (June-September) due to pore-water pressure rise.",
        "Real-time deformation tracking combined with early drainage management reduces rockfall incidents by up to 70%."
    ],
    "monsoon": [
        "Monsoon Safety Protocol: Clear crest catch-drains before heavy rain, watch soil moisture (>65% raises risk rapidly), and halt undercutting during >30 mm/hr rainfall."
    ],
    "image": [
        "In Image Analysis mode, upload a clear photograph of the rock slope. Our vision analyzer computes brightness, Sobel fracture edge intensity, texture variance, and gradient slope automatically."
    ],
    "help": [
        "I can help with:\n- Geotechnical risk factors (slope, rain, seismic)\n- Prevention & reinforcement tips\n- Monsoon safety protocols\n- Emergency contacts\n- Image analysis tips\n\nTap a quick topic above or ask anything!"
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
