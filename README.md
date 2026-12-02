# 🛡️ ZeroDayShield - AI-Powered Zero-Day Attack Detection System

A Flask-based web application that uses machine learning anomaly detection to identify potential zero-day attacks in uploaded data files.

## Features

- **File Upload**: CSV, JSON, and TXT/Log file support with drag-and-drop
- **AI Detection**: Isolation Forest & One-Class SVM anomaly detection
- **Risk Scoring**: Low / Medium / High risk classification
- **Explainable AI**: Per-row explanations showing top contributing features
- **Real-Time Mode**: Streaming simulation with live charts and alerts
- **Dashboard**: Interactive charts (distribution, feature importance, heatmap, score histogram)
- **Report Export**: CSV and PDF report generation
- **Admin Panel**: Threshold tuning, model upload, history management
- **Continuous Learning**: Feedback collection for model retraining
- **Alert System**: Visual and audio alerts for detected attacks

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate sample data (optional)
python generate_sample_data.py

# 4. Run the application
python app.py
```

Visit `http://localhost:5000` in your browser.

## Project Structure

```
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── generate_sample_data.py # Sample dataset generator
├── database.db            # SQLite database (auto-created)
├── model/                 # Trained model storage
│   └── anomaly_model.pkl  # (auto-created on first analysis)
├── uploads/               # Uploaded files storage
├── static/
│   ├── css/style.css      # Cybersecurity dark theme
│   └── js/
│       ├── app.js         # Upload & file handling
│       └── dashboard.js   # Charts & results display
├── templates/
│   ├── index.html         # Upload page
│   ├── dashboard.html     # Results dashboard
│   ├── admin.html         # Admin panel
│   └── stream.html        # Real-time streaming view
└── utils/
    ├── preprocess.py      # Data cleaning & transformation
    ├── predict.py         # Anomaly detection & scoring
    └── explain.py         # Explainable AI module
```

## Usage

1. Upload a data file (CSV/JSON/TXT)
2. Preview the first 10 rows
3. Click "Analyze for Zero-Day Attacks"
4. View the dashboard with charts and detailed results
5. Click "Explain" on any row to see why it was flagged
6. Export results as CSV or PDF
7. Use the Admin panel to adjust sensitivity thresholds

## How It Works

The system uses **Isolation Forest** (default) for unsupervised anomaly detection:
1. **Preprocessing**: Missing values → median/mode fill, categorical → label encoding, numeric → standard scaling
2. **Detection**: The model learns normal patterns and flags outliers
3. **Classification**: Anomaly scores are mapped to Normal / Suspicious / Zero-Day Attack based on configurable thresholds
4. **Explanation**: Perturbation-based feature importance shows which features drove each prediction

## License

MIT
