# AI-Based Rockfall Prediction and Alert System

## Overview
A production-ready AI-based web application for predicting rockfall risks in open-pit mines. The system uses a Random Forest ML model to analyze geotechnical parameters and provide risk assessments with preventive solutions.

## Features
- **Dual Prediction Modes**: Manual input of 7 geotechnical parameters or image-based analysis
- **ML-Powered Risk Assessment**: RandomForest classifier with 200 estimators
- **User Authentication**: Secure signup/login with password hashing
- **Hidden Admin Dashboard**: User management, prediction logs, system monitoring
- **Interactive Maps**: Leaflet.js integration showing India's open-pit mines with risk markers
- **AI Chatbot**: Rule-based assistant for safety queries
- **Report Generation**: Export to PDF, Excel, Word, CSV
- **Alert System**: High-risk popup alerts with history logging
- **Dark/Light Mode**: Toggle between themes

## Tech Stack
- **Backend**: Python Flask
- **Frontend**: HTML, CSS, JavaScript, Bootstrap 5
- **Database**: SQLite3
- **ML**: scikit-learn (RandomForest)
- **Charts**: Chart.js
- **Maps**: Leaflet.js

## Project Structure
```
├── main.py              # Flask app entry point
├── train.py             # ML model training
├── utils.py             # Helper functions
├── templates/           # HTML templates
│   ├── base.html        # Base template with nav & chatbot
│   ├── login.html       # Login page
│   ├── signup.html      # Registration page
│   ├── dashboard.html   # User dashboard
│   ├── prediction.html  # Risk prediction interface
│   ├── admin.html       # Admin dashboard
│   ├── contact.html     # Team contact page
│   └── reports.html     # Reports & downloads
├── static/
│   ├── css/style.css    # Custom styles
│   ├── js/main.js       # JavaScript functions
│   ├── images/          # Static images
│   └── uploads/         # User uploads
├── data/                # Dataset & database
└── model/               # Trained ML model
```

## Running the Application
```bash
python main.py
```
The application will:
1. Create necessary directories
2. Initialize SQLite database
3. Train the ML model (if not cached)
4. Start the Flask server on port 5000

## Authentication
- **User Signup**: Name, age, email, contact, occupation, profile image
- **Admin Access**: farmhub04@gmail.com / farmhub@1234 (hidden)

## API Endpoints
- `/api/chatbot` - POST: Chatbot queries
- `/api/mines` - GET: India mine locations
- `/api/regions` - GET: Top 10 rockfall-prone regions
- `/api/metrics` - GET: Model performance metrics

## Recent Changes
- Initial build: Complete rockfall prediction system
- All 11 MVP features implemented
- Bootstrap 5 responsive UI with dark mode
