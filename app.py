"""
Zero-Day Attack Detection System
=================================
Flask application that provides AI-powered anomaly detection
for identifying potential zero-day attacks in uploaded data files.

Features:
- File upload (CSV, JSON, TXT/Log)
- Automated preprocessing pipeline
- Isolation Forest / One-Class SVM anomaly detection
- Risk scoring and classification
- Interactive dashboard with Chart.js visualizations
- Explainable AI for flagged anomalies
- Report export (CSV/PDF)
- Admin controls for threshold tuning and model management
- Real-time streaming simulation
- Continuous learning with feedback system
"""

from flask import (
    Flask, render_template, request, jsonify,
    send_file, redirect, url_for, flash, session
)
from werkzeug.utils import secure_filename
import os
import json
import uuid
import sqlite3
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from utils.preprocess import load_file, preprocess_data, get_preview
from utils.predict import predict_anomalies, get_feature_importance, get_or_create_model, DEFAULT_THRESHOLDS
from utils.explain import explain_prediction, batch_explain

# ──────────────────────────────────────────────
# App Configuration
# ──────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
MODEL_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
ALLOWED_EXTENSIONS = {'csv', 'json', 'txt', 'log'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

# ──────────────────────────────────────────────
# Database Setup
# ──────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'database.db')


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables for storing analysis results and feedback."""
    conn = get_db()
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS uploads (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            original_name TEXT NOT NULL,
            upload_time TEXT NOT NULL,
            file_size INTEGER,
            row_count INTEGER,
            column_count INTEGER,
            status TEXT DEFAULT 'uploaded'
        );

        CREATE TABLE IF NOT EXISTS analysis_results (
            id TEXT PRIMARY KEY,
            upload_id TEXT NOT NULL,
            analysis_time TEXT NOT NULL,
            total_records INTEGER,
            anomalies_detected INTEGER,
            zero_day_attacks INTEGER,
            suspicious INTEGER,
            attack_percentage REAL,
            thresholds TEXT,
            results_json TEXT,
            stats_json TEXT,
            feature_importance TEXT,
            FOREIGN KEY (upload_id) REFERENCES uploads(id)
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id TEXT NOT NULL,
            row_number INTEGER NOT NULL,
            original_classification TEXT,
            user_classification TEXT,
            feedback_time TEXT NOT NULL,
            FOREIGN KEY (analysis_id) REFERENCES analysis_results(id)
        );

        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    ''')
    # Insert default thresholds if not exist
    for key, val in DEFAULT_THRESHOLDS.items():
        conn.execute(
            'INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)',
            (f'threshold_{key}', str(val))
        )
    conn.commit()
    conn.close()


init_db()


# ──────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_thresholds():
    """Load current thresholds from database."""
    conn = get_db()
    rows = conn.execute("SELECT key, value FROM settings WHERE key LIKE 'threshold_%'").fetchall()
    conn.close()
    thresholds = {}
    for row in rows:
        key = row['key'].replace('threshold_', '')
        thresholds[key] = float(row['value'])
    return thresholds if thresholds else DEFAULT_THRESHOLDS.copy()


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route('/')
def index():
    """Main page with file upload and recent analyses."""
    conn = get_db()
    recent = conn.execute(
        'SELECT u.*, a.anomalies_detected, a.zero_day_attacks, a.id as analysis_id '
        'FROM uploads u LEFT JOIN analysis_results a ON u.id = a.upload_id '
        'ORDER BY u.upload_time DESC LIMIT 10'
    ).fetchall()
    conn.close()
    return render_template('index.html', recent_uploads=recent)


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Handle file upload:
    1. Validate file type and size
    2. Save to uploads directory
    3. Load and preview data
    4. Store metadata in database
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

    # Generate unique filename
    file_id = str(uuid.uuid4())
    ext = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{file_id}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    file_size = os.path.getsize(filepath)

    try:
        df = load_file(filepath, filename)
        preview_data, columns, total_rows = get_preview(df)

        # Store in database
        conn = get_db()
        conn.execute(
            'INSERT INTO uploads (id, filename, original_name, upload_time, file_size, row_count, column_count) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (file_id, filename, file.filename, datetime.now().isoformat(),
             file_size, total_rows, len(columns))
        )
        conn.commit()
        conn.close()

        return jsonify({
            'success': True,
            'file_id': file_id,
            'filename': file.filename,
            'preview': preview_data,
            'columns': columns,
            'total_rows': total_rows,
            'file_size': file_size
        })

    except Exception as e:
        os.remove(filepath)
        return jsonify({'error': f'Failed to parse file: {str(e)}'}), 400


@app.route('/analyze/<file_id>', methods=['POST'])
def analyze(file_id):
    """
    Run anomaly detection on uploaded file:
    1. Load the file
    2. Preprocess (handle missing values, encode, scale)
    3. Run anomaly detection model
    4. Calculate feature importance
    5. Generate explanations for anomalies
    6. Store results in database
    """
    conn = get_db()
    upload = conn.execute('SELECT * FROM uploads WHERE id = ?', (file_id,)).fetchone()
    if not upload:
        conn.close()
        return jsonify({'error': 'File not found'}), 404

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], upload['filename'])
    if not os.path.exists(filepath):
        conn.close()
        return jsonify({'error': 'File no longer exists'}), 404

    try:
        # Load and preprocess
        df_raw = load_file(filepath, upload['filename'])
        df_processed, feature_names, scaler, encoders, original_cols = preprocess_data(df_raw)

        # Get thresholds
        thresholds = get_thresholds()

        # Run prediction
        results_df, stats = predict_anomalies(df_processed, thresholds=thresholds, model_dir=MODEL_FOLDER)

        # Feature importance
        importance = get_feature_importance(df_processed, model_dir=MODEL_FOLDER)

        # Generate explanations for anomalies
        anomaly_mask = results_df['classification'] != 'Normal'
        anomaly_indices = results_df[anomaly_mask].index.tolist()

        model = get_or_create_model(MODEL_FOLDER)
        explanations = batch_explain(df_processed, model, feature_names, anomaly_indices, max_explanations=100)

        # Store results
        analysis_id = str(uuid.uuid4())

        # Add explanations to results
        results_list = results_df.to_dict(orient='records')
        exp_map = {e['row_index']: e for e in explanations if 'error' not in e}
        for r in results_list:
            idx = r['row_number'] - 1
            if idx in exp_map:
                r['explanation'] = exp_map[idx].get('explanation_text', '')
                r['top_features'] = exp_map[idx].get('top_features', {})

        conn.execute(
            'INSERT INTO analysis_results (id, upload_id, analysis_time, total_records, '
            'anomalies_detected, zero_day_attacks, suspicious, attack_percentage, '
            'thresholds, results_json, stats_json, feature_importance) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (analysis_id, file_id, datetime.now().isoformat(),
             stats['total_records'], stats['anomalies_detected'],
             stats['zero_day_attacks'], stats['suspicious'],
             stats['attack_percentage'], json.dumps(thresholds),
             json.dumps(results_list), json.dumps(stats),
             json.dumps(importance))
        )
        conn.execute('UPDATE uploads SET status = ? WHERE id = ?', ('analyzed', file_id))
        conn.commit()
        conn.close()

        return jsonify({
            'success': True,
            'analysis_id': analysis_id,
            'stats': stats,
            'results': results_list,
            'feature_importance': importance,
            'feature_names': feature_names
        })

    except Exception as e:
        conn.close()
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/dashboard/<analysis_id>')
def dashboard(analysis_id):
    """Display analysis results dashboard."""
    conn = get_db()
    analysis = conn.execute(
        'SELECT a.*, u.original_name FROM analysis_results a '
        'JOIN uploads u ON a.upload_id = u.id WHERE a.id = ?',
        (analysis_id,)
    ).fetchone()
    conn.close()

    if not analysis:
        flash('Analysis not found', 'error')
        return redirect(url_for('index'))

    return render_template('dashboard.html',
        analysis=analysis,
        stats=json.loads(analysis['stats_json']),
        results=json.loads(analysis['results_json']),
        feature_importance=json.loads(analysis['feature_importance']),
        filename=analysis['original_name']
    )


@app.route('/explain/<analysis_id>/<int:row_number>')
def explain_row(analysis_id, row_number):
    """Get detailed explanation for a specific row."""
    conn = get_db()
    analysis = conn.execute('SELECT * FROM analysis_results WHERE id = ?', (analysis_id,)).fetchone()
    conn.close()

    if not analysis:
        return jsonify({'error': 'Analysis not found'}), 404

    results = json.loads(analysis['results_json'])
    row_data = next((r for r in results if r['row_number'] == row_number), None)

    if not row_data:
        return jsonify({'error': 'Row not found'}), 404

    return jsonify({
        'row_number': row_number,
        'classification': row_data.get('classification', 'Unknown'),
        'anomaly_score': row_data.get('anomaly_score', 0),
        'risk_level': row_data.get('risk_level', 'Unknown'),
        'explanation': row_data.get('explanation', 'No explanation available'),
        'top_features': row_data.get('top_features', {})
    })


@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """
    Continuous Learning: Store user feedback on predictions.
    Allows admin to mark predictions as correct/incorrect
    for future model retraining.
    """
    data = request.json
    conn = get_db()
    conn.execute(
        'INSERT INTO feedback (analysis_id, row_number, original_classification, '
        'user_classification, feedback_time) VALUES (?, ?, ?, ?, ?)',
        (data['analysis_id'], data['row_number'],
         data['original_classification'], data['user_classification'],
         datetime.now().isoformat())
    )
    conn.commit()
    conn.close()
    return jsonify({'success': True})


@app.route('/export/<analysis_id>/<format>')
def export_results(analysis_id, format):
    """
    Export analysis results as CSV or PDF.
    Includes summary statistics, detailed results, and graphs.
    """
    conn = get_db()
    analysis = conn.execute(
        'SELECT a.*, u.original_name FROM analysis_results a '
        'JOIN uploads u ON a.upload_id = u.id WHERE a.id = ?',
        (analysis_id,)
    ).fetchone()
    conn.close()

    if not analysis:
        return jsonify({'error': 'Analysis not found'}), 404

    results = json.loads(analysis['results_json'])
    stats = json.loads(analysis['stats_json'])

    if format == 'csv':
        df = pd.DataFrame(results)
        output = io.BytesIO()
        df.to_csv(output, index=False)
        output.seek(0)
        return send_file(output, mimetype='text/csv',
                        as_attachment=True,
                        download_name=f'analysis_{analysis_id[:8]}.csv')

    elif format == 'pdf':
        from fpdf import FPDF

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font('Helvetica', 'B', 18)
        pdf.cell(0, 15, 'Zero-Day Attack Detection Report', ln=True, align='C')
        pdf.set_font('Helvetica', '', 10)
        pdf.cell(0, 8, f'File: {analysis["original_name"]}', ln=True)
        pdf.cell(0, 8, f'Analysis Date: {analysis["analysis_time"]}', ln=True)
        pdf.ln(5)

        # Summary
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, 'Summary', ln=True)
        pdf.set_font('Helvetica', '', 10)
        for key, val in stats.items():
            label = key.replace('_', ' ').title()
            pdf.cell(0, 7, f'{label}: {val}', ln=True)
        pdf.ln(5)

        # Results table
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, 'Detected Anomalies', ln=True)
        pdf.set_font('Helvetica', 'B', 8)

        col_widths = [20, 30, 35, 35, 25]
        headers = ['Row', 'Score', 'Prediction', 'Classification', 'Risk']
        for i, h in enumerate(headers):
            pdf.cell(col_widths[i], 7, h, border=1)
        pdf.ln()

        pdf.set_font('Helvetica', '', 8)
        anomalies = [r for r in results if r['classification'] != 'Normal']
        for r in anomalies[:100]:
            if r['classification'] == 'Zero-Day Attack':
                pdf.set_fill_color(255, 200, 200)
            elif r['classification'] == 'Suspicious':
                pdf.set_fill_color(255, 255, 200)
            else:
                pdf.set_fill_color(255, 255, 255)

            pdf.cell(col_widths[0], 6, str(r['row_number']), border=1, fill=True)
            pdf.cell(col_widths[1], 6, str(r['anomaly_score']), border=1, fill=True)
            pdf.cell(col_widths[2], 6, r['prediction'], border=1, fill=True)
            pdf.cell(col_widths[3], 6, r['classification'], border=1, fill=True)
            pdf.cell(col_widths[4], 6, r['risk_level'], border=1, fill=True)
            pdf.ln()

        output = io.BytesIO()
        pdf.output(output)
        output.seek(0)
        return send_file(output, mimetype='application/pdf',
                        as_attachment=True,
                        download_name=f'report_{analysis_id[:8]}.pdf')

    return jsonify({'error': 'Invalid format'}), 400


@app.route('/admin')
def admin():
    """Admin panel for threshold tuning, model management, and logs."""
    conn = get_db()
    thresholds = get_thresholds()
    history = conn.execute(
        'SELECT a.*, u.original_name FROM analysis_results a '
        'JOIN uploads u ON a.upload_id = u.id '
        'ORDER BY a.analysis_time DESC'
    ).fetchall()
    feedback_count = conn.execute('SELECT COUNT(*) as cnt FROM feedback').fetchone()['cnt']
    conn.close()
    return render_template('admin.html',
        thresholds=thresholds,
        history=history,
        feedback_count=feedback_count
    )


@app.route('/admin/thresholds', methods=['POST'])
def update_thresholds():
    """Update anomaly detection thresholds."""
    data = request.json
    conn = get_db()
    for key, val in data.items():
        conn.execute(
            'INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)',
            (f'threshold_{key}', str(val))
        )
    conn.commit()
    conn.close()
    return jsonify({'success': True})


@app.route('/admin/upload_model', methods=['POST'])
def upload_model():
    """Allow admin to upload a new trained model file."""
    if 'model' not in request.files:
        return jsonify({'error': 'No model file'}), 400

    file = request.files['model']
    if not file.filename.endswith('.pkl'):
        return jsonify({'error': 'Only .pkl files supported'}), 400

    filepath = os.path.join(MODEL_FOLDER, 'anomaly_model.pkl')
    file.save(filepath)
    return jsonify({'success': True, 'message': 'Model updated successfully'})


@app.route('/admin/delete/<upload_id>', methods=['DELETE'])
def delete_upload(upload_id):
    """Delete an upload and its associated analysis results."""
    conn = get_db()
    upload = conn.execute('SELECT * FROM uploads WHERE id = ?', (upload_id,)).fetchone()
    if upload:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], upload['filename'])
        if os.path.exists(filepath):
            os.remove(filepath)
        conn.execute('DELETE FROM analysis_results WHERE upload_id = ?', (upload_id,))
        conn.execute('DELETE FROM uploads WHERE id = ?', (upload_id,))
        conn.commit()
    conn.close()
    return jsonify({'success': True})


@app.route('/stream/<file_id>')
def stream_view(file_id):
    """Real-time streaming simulation page."""
    return render_template('stream.html', file_id=file_id)


@app.route('/api/stream/<file_id>')
def stream_data(file_id):
    """
    Simulate real-time streaming by processing file row by row.
    Returns a batch of rows with predictions for streaming display.
    """
    conn = get_db()
    upload = conn.execute('SELECT * FROM uploads WHERE id = ?', (file_id,)).fetchone()
    conn.close()

    if not upload:
        return jsonify({'error': 'File not found'}), 404

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], upload['filename'])
    offset = int(request.args.get('offset', 0))
    batch_size = int(request.args.get('batch_size', 10))

    try:
        df_raw = load_file(filepath, upload['filename'])
        total = len(df_raw)

        if offset >= total:
            return jsonify({'done': True, 'total': total})

        batch = df_raw.iloc[offset:offset + batch_size]
        df_processed, feature_names, _, _, _ = preprocess_data(batch)
        results_df, stats = predict_anomalies(df_processed, model_dir=MODEL_FOLDER)

        return jsonify({
            'done': False,
            'offset': offset,
            'batch_size': len(batch),
            'total': total,
            'results': results_df.to_dict(orient='records'),
            'stats': stats
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ──────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
