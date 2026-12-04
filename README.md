# FinGuard — Financial Market Anomaly Detection

FinGuard is an AI-powered financial market anomaly detection system designed to identify unusual stock market movements using machine learning and statistical techniques.

## Features

- Historical OHLCV market data analysis
- Financial feature engineering
- Isolation Forest anomaly detection
- Robust statistical anomaly detection
- Hybrid anomaly scoring
- Walk-forward validation
- Anomaly investigation and explainability
- Interactive React dashboard
- FastAPI backend

## Technology Stack

**Backend:** Python, FastAPI, Scikit-learn

**Frontend:** React, Vite, JavaScript

**Data Analysis:** Pandas, NumPy

**Visualization:** Recharts

## Project Structure

```text
Financial-Anomaly-Detection/
├── dashboard/
│   ├── backend/
│   ├── frontend/
│   └── src/
├── tests/
├── requirements.txt
├── package.json
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/manishkumarsinghjh/Financial-Anomaly-Detection.git
cd Financial-Anomaly-Detection
```

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Install frontend dependencies:

```bash
cd dashboard/frontend
npm install
```

## Run Backend

From the project root:

```bash
python -m uvicorn dashboard.backend.main:app --reload
```

Backend API: http://127.0.0.1:8000

API Documentation: http://127.0.0.1:8000/docs

Saving manual anomaly labels requires the `LABEL_API_TOKEN` environment variable; the dashboard asks for the same value.

## Run Frontend

From the frontend directory:

```bash
npm run dev
```

Dashboard: http://localhost:5173

## Disclaimer

This project is intended for educational and research purposes. Anomaly detection results are not financial advice or proof of market manipulation.
