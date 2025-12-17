import os
import sys
import sqlite3
from datetime import datetime
from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'rockfall-prediction-secret-key-2024')
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
DB_PATH = 'data/rockfall.db'
ADMIN_EMAIL = 'farmhub04@gmail.com'
ADMIN_PASSWORD = 'farmhub@1234'

def ensure_directories():
    dirs = ['static/uploads', 'static/css', 'static/js', 'static/images', 'data', 'model']
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def init_database():
    os.makedirs('data', exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        age INTEGER,
        email TEXT UNIQUE NOT NULL,
        contact TEXT,
        occupation TEXT,
        profile_image TEXT,
        password_hash TEXT NOT NULL,
        is_admin INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        risk_level TEXT,
        slope_nature TEXT,
        danger_distance TEXT,
        input_mode TEXT,
        rainfall_intensity REAL,
        slope_angle REAL,
        soil_moisture REAL,
        temperature REAL,
        seismic_magnitude REAL,
        rock_type INTEGER,
        deformation_rate REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        prediction_id INTEGER,
        alert_type TEXT,
        message TEXT,
        is_read INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id),
        FOREIGN KEY (prediction_id) REFERENCES predictions(id)
    )''')
    
    c.execute("SELECT * FROM users WHERE email = ?", (ADMIN_EMAIL,))
    if not c.fetchone():
        c.execute('''INSERT INTO users (name, email, password_hash, is_admin, occupation) 
                     VALUES (?, ?, ?, 1, ?)''',
                  ('Admin', ADMIN_EMAIL, generate_password_hash(ADMIN_PASSWORD), 'System Administrator'))
    
    conn.commit()
    conn.close()
    print("Database initialized successfully")

def train_model_if_needed():
    if not os.path.exists('model/trained_model.pkl'):
        print("Training ML model...")
        from train import train_model
        train_model()
        print("Model training complete")
    else:
        print("Model already exists, skipping training")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        if not session.get('is_admin'):
            flash('Access denied. Admin privileges required.', 'danger')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    if 'user_id' in session:
        if session.get('is_admin'):
            return redirect(url_for('admin'))
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            session['user_email'] = user['email']
            session['is_admin'] = bool(user['is_admin'])
            
            if user['is_admin']:
                return redirect(url_for('admin'))
            return redirect(url_for('dashboard'))
        
        flash('Invalid email or password.', 'danger')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name')
        age = request.form.get('age')
        email = request.form.get('email')
        contact = request.form.get('contact')
        occupation = request.form.get('occupation')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('signup.html')
        
        profile_image = None
        if 'profile_image' in request.files:
            file = request.files['profile_image']
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(f"{email}_{file.filename}")
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                profile_image = filename
        
        try:
            conn = get_db()
            conn.execute('''INSERT INTO users (name, age, email, contact, occupation, profile_image, password_hash)
                           VALUES (?, ?, ?, ?, ?, ?, ?)''',
                        (name, age, email, contact, occupation, profile_image, generate_password_hash(password)))
            conn.commit()
            conn.close()
            
            flash('Account created successfully! Please log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists. Please use a different email.', 'danger')
    
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    
    predictions = conn.execute('''SELECT * FROM predictions WHERE user_id = ? 
                                  ORDER BY created_at DESC LIMIT 10''', 
                               (session['user_id'],)).fetchall()
    
    stats = conn.execute('''SELECT risk_level, COUNT(*) as count 
                           FROM predictions WHERE user_id = ? 
                           GROUP BY risk_level''', (session['user_id'],)).fetchall()
    
    monthly_stats = conn.execute('''SELECT strftime('%Y-%m', created_at) as month, 
                                    risk_level, COUNT(*) as count 
                                    FROM predictions WHERE user_id = ? 
                                    GROUP BY month, risk_level 
                                    ORDER BY month DESC LIMIT 36''', 
                                 (session['user_id'],)).fetchall()
    
    alerts = conn.execute('''SELECT * FROM alerts WHERE user_id = ? AND is_read = 0 
                            ORDER BY created_at DESC LIMIT 5''', 
                         (session['user_id'],)).fetchall()
    conn.close()
    
    return render_template('dashboard.html', user=user, predictions=predictions, 
                          stats=stats, monthly_stats=monthly_stats, alerts=alerts)

@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    result = None
    
    if request.method == 'POST':
        from utils import predict_risk, analyze_image
        
        mode = request.form.get('mode', 'manual')
        
        if mode == 'manual':
            features = {
                'rainfall_intensity': float(request.form.get('rainfall_intensity', 0)),
                'slope_angle': float(request.form.get('slope_angle', 0)),
                'soil_moisture': float(request.form.get('soil_moisture', 0)),
                'temperature': float(request.form.get('temperature', 0)),
                'seismic_magnitude': float(request.form.get('seismic_magnitude', 0)),
                'rock_type': int(request.form.get('rock_type', 0)),
                'deformation_rate': float(request.form.get('deformation_rate', 0))
            }
        else:
            if 'site_image' not in request.files:
                flash('Please upload an image.', 'warning')
                return render_template('prediction.html', result=None)
            
            file = request.files['site_image']
            if file.filename == '':
                flash('No image selected.', 'warning')
                return render_template('prediction.html', result=None)
            
            if file and allowed_file(file.filename):
                filename = secure_filename(f"analysis_{session['user_id']}_{file.filename}")
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                features = analyze_image(filepath)
                if features is None:
                    flash('Error analyzing image. Please try again.', 'danger')
                    return render_template('prediction.html', result=None)
            else:
                flash('Invalid file type. Please upload an image.', 'warning')
                return render_template('prediction.html', result=None)
        
        result = predict_risk(features)
        
        conn = get_db()
        cursor = conn.execute('''INSERT INTO predictions 
                    (user_id, risk_level, slope_nature, danger_distance, input_mode,
                     rainfall_intensity, slope_angle, soil_moisture, temperature,
                     seismic_magnitude, rock_type, deformation_rate)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                   (session['user_id'], result['risk_level'], result['slope_nature'],
                    result['danger_distance'], mode, features['rainfall_intensity'],
                    features['slope_angle'], features['soil_moisture'], features['temperature'],
                    features['seismic_magnitude'], features['rock_type'], features['deformation_rate']))
        
        prediction_id = cursor.lastrowid
        
        if result['risk_level'] == 'High':
            conn.execute('''INSERT INTO alerts (user_id, prediction_id, alert_type, message)
                           VALUES (?, ?, ?, ?)''',
                        (session['user_id'], prediction_id, 'HIGH_RISK',
                         f"CRITICAL ALERT: High rockfall risk detected! Immediate action required."))
        
        conn.commit()
        conn.close()
    
    return render_template('prediction.html', result=result)

@app.route('/admin')
@admin_required
def admin():
    conn = get_db()
    users = conn.execute('SELECT * FROM users WHERE is_admin = 0 ORDER BY created_at DESC').fetchall()
    
    total_predictions = conn.execute('SELECT COUNT(*) as count FROM predictions').fetchone()['count']
    
    risk_stats = conn.execute('''SELECT risk_level, COUNT(*) as count 
                                FROM predictions GROUP BY risk_level''').fetchall()
    
    recent_predictions = conn.execute('''SELECT p.*, u.name, u.email 
                                        FROM predictions p 
                                        JOIN users u ON p.user_id = u.id 
                                        ORDER BY p.created_at DESC LIMIT 20''').fetchall()
    
    alerts = conn.execute('''SELECT a.*, u.name, u.email 
                            FROM alerts a 
                            JOIN users u ON a.user_id = u.id 
                            ORDER BY a.created_at DESC LIMIT 20''').fetchall()
    conn.close()
    
    return render_template('admin.html', users=users, total_predictions=total_predictions,
                          risk_stats=risk_stats, recent_predictions=recent_predictions, alerts=alerts)

@app.route('/admin/user/<int:user_id>', methods=['GET', 'POST', 'DELETE'])
@admin_required
def admin_user(user_id):
    conn = get_db()
    
    if request.method == 'DELETE':
        conn.execute('DELETE FROM predictions WHERE user_id = ?', (user_id,))
        conn.execute('DELETE FROM alerts WHERE user_id = ?', (user_id,))
        conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        occupation = request.form.get('occupation')
        
        conn.execute('UPDATE users SET name = ?, email = ?, occupation = ? WHERE id = ?',
                    (name, email, occupation, user_id))
        conn.commit()
        conn.close()
        flash('User updated successfully.', 'success')
        return redirect(url_for('admin'))
    
    user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    return jsonify(dict(user))

@app.route('/contact')
def contact():
    team = [
        {
            'name': 'Dr. Rajesh Kumar',
            'role': 'Project Lead & Mining Engineer',
            'email': 'rajesh.kumar@rockfall.ai',
            'phone': '+91 98765 43210',
            'image': 'admin'
        },
        {
            'name': 'Priya Sharma',
            'role': 'Geotechnical Analyst',
            'email': 'priya.sharma@rockfall.ai',
            'phone': '+91 98765 43211',
            'image': 'user1'
        },
        {
            'name': 'Amit Patel',
            'role': 'ML Engineer',
            'email': 'amit.patel@rockfall.ai',
            'phone': '+91 98765 43212',
            'image': 'user2'
        },
        {
            'name': 'Sneha Reddy',
            'role': 'Safety Officer',
            'email': 'sneha.reddy@rockfall.ai',
            'phone': '+91 98765 43213',
            'image': 'user3'
        }
    ]
    return render_template('contact.html', team=team)

@app.route('/reports')
@login_required
def reports():
    conn = get_db()
    predictions = conn.execute('''SELECT * FROM predictions WHERE user_id = ? 
                                  ORDER BY created_at DESC''', 
                               (session['user_id'],)).fetchall()
    conn.close()
    return render_template('reports.html', predictions=predictions)

@app.route('/download/<format>')
@login_required
def download_report(format):
    conn = get_db()
    predictions = conn.execute('''SELECT * FROM predictions WHERE user_id = ? 
                                  ORDER BY created_at DESC''', 
                               (session['user_id'],)).fetchall()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    conn.close()
    
    if format == 'csv':
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(['Date', 'Risk Level', 'Slope Nature', 'Danger Distance', 'Mode'])
        
        for p in predictions:
            writer.writerow([p['created_at'], p['risk_level'], p['slope_nature'], 
                           p['danger_distance'], p['input_mode']])
        
        output.seek(0)
        return send_file(
            io.BytesIO(output.getvalue().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'rockfall_report_{datetime.now().strftime("%Y%m%d")}.csv'
        )
    
    elif format == 'pdf':
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        import io
        
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        elements = []
        styles = getSampleStyleSheet()
        
        elements.append(Paragraph("Rockfall Prediction Report", styles['Heading1']))
        elements.append(Paragraph(f"User: {user['name']}", styles['Normal']))
        elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
        elements.append(Spacer(1, 20))
        
        data = [['Date', 'Risk Level', 'Slope Nature', 'Danger Distance']]
        for p in predictions[:20]:
            data.append([str(p['created_at'])[:16], p['risk_level'], 
                        p['slope_nature'], p['danger_distance']])
        
        table = Table(data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        elements.append(table)
        
        doc.build(elements)
        buffer.seek(0)
        
        return send_file(
            buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'rockfall_report_{datetime.now().strftime("%Y%m%d")}.pdf'
        )
    
    elif format == 'excel':
        import pandas as pd
        import io
        
        data = []
        for p in predictions:
            data.append({
                'Date': p['created_at'],
                'Risk Level': p['risk_level'],
                'Slope Nature': p['slope_nature'],
                'Danger Distance': p['danger_distance'],
                'Input Mode': p['input_mode'],
                'Rainfall Intensity': p['rainfall_intensity'],
                'Slope Angle': p['slope_angle'],
                'Soil Moisture': p['soil_moisture']
            })
        
        df = pd.DataFrame(data)
        buffer = io.BytesIO()
        df.to_excel(buffer, index=False, engine='openpyxl')
        buffer.seek(0)
        
        return send_file(
            buffer,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'rockfall_report_{datetime.now().strftime("%Y%m%d")}.xlsx'
        )
    
    elif format == 'word':
        from docx import Document
        import io
        
        doc = Document()
        doc.add_heading('Rockfall Prediction Report', 0)
        doc.add_paragraph(f"User: {user['name']}")
        doc.add_paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        
        table = doc.add_table(rows=1, cols=4)
        table.style = 'Table Grid'
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = 'Date'
        hdr_cells[1].text = 'Risk Level'
        hdr_cells[2].text = 'Slope Nature'
        hdr_cells[3].text = 'Danger Distance'
        
        for p in predictions[:20]:
            row_cells = table.add_row().cells
            row_cells[0].text = str(p['created_at'])[:16]
            row_cells[1].text = p['risk_level']
            row_cells[2].text = p['slope_nature']
            row_cells[3].text = p['danger_distance']
        
        buffer = io.BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        
        return send_file(
            buffer,
            mimetype='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            as_attachment=True,
            download_name=f'rockfall_report_{datetime.now().strftime("%Y%m%d")}.docx'
        )
    
    return redirect(url_for('reports'))

@app.route('/api/chatbot', methods=['POST'])
@login_required
def chatbot():
    from utils import get_chatbot_response
    
    message = request.json.get('message', '')
    response = get_chatbot_response(message)
    return jsonify({'response': response})

@app.route('/api/mines')
def get_mines():
    from utils import get_mines_data
    return jsonify(get_mines_data())

@app.route('/api/regions')
def get_regions():
    from utils import get_prone_regions
    return jsonify(get_prone_regions())

@app.route('/api/metrics')
@login_required
def get_metrics():
    from utils import get_model_metrics
    return jsonify(get_model_metrics())

@app.route('/api/mark-alert-read/<int:alert_id>', methods=['POST'])
@login_required
def mark_alert_read(alert_id):
    conn = get_db()
    conn.execute('UPDATE alerts SET is_read = 1 WHERE id = ? AND user_id = ?',
                (alert_id, session['user_id']))
    conn.commit()
    conn.close()
    return jsonify({'success': True})

@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

def setup():
    print("Setting up Rockfall Prediction System...")
    ensure_directories()
    init_database()
    train_model_if_needed()
    print("Setup complete!")

if __name__ == '__main__':
    setup()
    app.run(host='0.0.0.0', port=5000, debug=True)
