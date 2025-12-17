import os
import numpy as np
from PIL import Image
import joblib
import json
from datetime import datetime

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

def predict_risk(features):
    model, scaler, _ = load_model()
    
    feature_array = np.array([[
        features['rainfall_intensity'],
        features['slope_angle'],
        features['soil_moisture'],
        features['temperature'],
        features['seismic_magnitude'],
        features['rock_type'],
        features['deformation_rate']
    ]])
    
    scaled_features = scaler.transform(feature_array)
    prediction = model.predict(scaled_features)[0]
    probabilities = model.predict_proba(scaled_features)[0]
    
    result = generate_risk_report(prediction, probabilities, features)
    return result

def analyze_image(image_path):
    try:
        img = Image.open(image_path).convert('L')
        img = img.resize((200, 200))
        img_array = np.array(img)
        
        edges = detect_edges(img_array)
        edge_density = np.mean(edges) / 255.0
        
        texture_variance = np.var(img_array) / 10000
        
        gradient_y = np.gradient(img_array, axis=0)
        slope_estimate = np.mean(np.abs(gradient_y)) * 2
        
        dark_ratio = np.sum(img_array < 100) / img_array.size
        
        estimated_features = {
            'rainfall_intensity': min(max(edge_density * 80 + np.random.uniform(10, 30), 0), 100),
            'slope_angle': min(max(slope_estimate * 3 + 25, 15), 85),
            'soil_moisture': min(max((1 - dark_ratio) * 60 + 20, 10), 90),
            'temperature': 25.0,
            'seismic_magnitude': min(max(texture_variance * 3, 0), 6),
            'rock_type': int(dark_ratio * 4),
            'deformation_rate': min(max(edge_density * 40, 0), 50)
        }
        
        return estimated_features
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return None

def detect_edges(img_array):
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    from scipy import ndimage
    edge_x = ndimage.convolve(img_array.astype(float), sobel_x)
    edge_y = ndimage.convolve(img_array.astype(float), sobel_y)
    
    edges = np.sqrt(edge_x**2 + edge_y**2)
    edges = (edges / edges.max() * 255).astype(np.uint8) if edges.max() > 0 else edges
    
    return edges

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
    
    explanations = {
        'Low': f"Based on the analyzed parameters, the rockfall risk is LOW. The slope angle of {features.get('slope_angle', 'N/A'):.1f}° combined with current soil moisture levels ({features.get('soil_moisture', 'N/A'):.1f}%) indicate stable conditions. Seismic activity is minimal and surface deformation is within acceptable limits.",
        'Moderate': f"The analysis indicates MODERATE rockfall risk. The slope angle ({features.get('slope_angle', 'N/A'):.1f}°) and rainfall intensity ({features.get('rainfall_intensity', 'N/A'):.1f} mm/hour) suggest potential instability. Close monitoring is recommended. Surface deformation rate of {features.get('deformation_rate', 'N/A'):.1f} mm/day requires attention.",
        'High': f"CRITICAL ALERT: HIGH rockfall risk detected! The combination of steep slope angle ({features.get('slope_angle', 'N/A'):.1f}°), elevated soil moisture ({features.get('soil_moisture', 'N/A'):.1f}%), and surface deformation rate ({features.get('deformation_rate', 'N/A'):.1f} mm/day) indicates imminent danger. Evacuate the danger zone immediately."
    }
    
    solutions = {
        'Low': [
            "Maintain regular slope monitoring schedule",
            "Continue routine drainage maintenance",
            "Document any changes in surface conditions",
            "Schedule next comprehensive assessment in 60 days"
        ],
        'Moderate': [
            "Increase monitoring frequency to daily checks",
            "Install additional drainage if rainfall persists",
            "Place warning signs in affected areas",
            "Prepare evacuation routes",
            "Consider slope reinforcement measures"
        ],
        'High': [
            "EVACUATE all personnel from danger zone immediately",
            "Establish exclusion barriers at safe distance",
            "Deploy emergency response team",
            "Install real-time monitoring sensors",
            "Contact geotechnical emergency services",
            "Begin emergency slope stabilization"
        ]
    }
    
    awareness = {
        'Low': "Current conditions are stable, but remain vigilant for sudden weather changes or seismic activity that could alter risk levels.",
        'Moderate': "Conditions may deteriorate rapidly. Keep emergency contacts ready and ensure all workers know evacuation procedures.",
        'High': "This is a life-threatening situation. Do not enter the danger zone under any circumstances until cleared by safety officials."
    }
    
    precautions = {
        'Low': [
            "Wear standard PPE when near slopes",
            "Report any unusual sounds or ground movements",
            "Attend regular safety briefings"
        ],
        'Moderate': [
            "Maintain safe distance from slope face",
            "Keep communication devices charged and accessible",
            "Review evacuation procedures daily",
            "Avoid working near slopes during heavy rain"
        ],
        'High': [
            "Do NOT approach the affected area",
            "Follow all instructions from safety personnel",
            "Keep emergency contacts on speed dial",
            "Be prepared for immediate evacuation",
            "Monitor official communications for updates"
        ]
    }
    
    return {
        'risk_level': risk_level,
        'slope_nature': slope_nature_map[risk_level],
        'danger_distance': danger_distance_map[risk_level],
        'explanation': explanations[risk_level],
        'solutions': solutions[risk_level],
        'awareness': awareness[risk_level],
        'precautions': precautions[risk_level],
        'timeframe': timeframe_map[risk_level],
        'probabilities': {
            'Low': float(probabilities[0]),
            'Moderate': float(probabilities[1]),
            'High': float(probabilities[2])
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
    {"region": "Cuddapah Basin", "state": "Andhra Pradesh", "risk_factors": "Uranium mining, radiation hazards"}
]

def get_mines_data():
    return INDIA_MINES

def get_prone_regions():
    return TOP_10_PRONE_REGIONS

CHATBOT_RESPONSES = {
    "risk": [
        "Based on your latest prediction, I can help you understand your rockfall risk. Please check the Dashboard for detailed results.",
        "Your risk assessment is available in the Prediction section. Would you like me to explain the risk factors?",
    ],
    "prevention": [
        "Key prevention tips for rockfall hazards:\n1. Regular slope monitoring\n2. Proper drainage systems\n3. Rock bolting and mesh installation\n4. Vegetation on stable slopes\n5. Early warning systems",
        "Preventive measures depend on your risk level. For high-risk areas: immediate evacuation and barrier installation. For moderate: increased monitoring and drainage improvement.",
    ],
    "emergency": [
        "Emergency Contacts:\n- National Disaster Response: 1078\n- Mining Emergency: 1800-180-6060\n- Police: 100\n- Ambulance: 108",
        "In case of emergency, evacuate immediately and call the National Disaster Response helpline at 1078.",
    ],
    "statistics": [
        "India records approximately 50-100 significant rockfall incidents annually in open-pit mines. The monsoon season (June-September) sees 60% of these events.",
        "Historical data shows that proper monitoring can reduce rockfall incidents by up to 70%. Check your Dashboard for year-wise statistics.",
    ],
    "help": [
        "I can help you with:\n- Rockfall risk assessment\n- Prevention tips\n- Emergency contacts\n- Statistics and trends\n- Safety guidelines\n\nJust ask me anything!",
    ],
    "default": [
        "I'm here to help with rockfall safety information. You can ask about risk assessment, prevention tips, emergency contacts, or statistics.",
        "I didn't quite understand that. Try asking about 'risk', 'prevention', 'emergency contacts', or 'statistics'.",
    ]
}

def get_chatbot_response(message):
    message_lower = message.lower()
    
    if any(word in message_lower for word in ['risk', 'danger', 'safe', 'hazard']):
        return np.random.choice(CHATBOT_RESPONSES['risk'])
    elif any(word in message_lower for word in ['prevent', 'tip', 'solution', 'measure', 'protect']):
        return np.random.choice(CHATBOT_RESPONSES['prevention'])
    elif any(word in message_lower for word in ['emergency', 'contact', 'help', 'call', 'phone']):
        return np.random.choice(CHATBOT_RESPONSES['emergency'])
    elif any(word in message_lower for word in ['statistic', 'data', 'history', 'trend', 'year']):
        return np.random.choice(CHATBOT_RESPONSES['statistics'])
    elif any(word in message_lower for word in ['hello', 'hi', 'hey', 'help', 'what can']):
        return np.random.choice(CHATBOT_RESPONSES['help'])
    else:
        return np.random.choice(CHATBOT_RESPONSES['default'])
