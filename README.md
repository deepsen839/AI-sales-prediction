# End-to-End Time Series Forecasting System with API

## Overview

This project is a production-style time series forecasting system designed to predict the next 8 weeks of sales for each state using historical sales data.

The system:
- Trains multiple forecasting models
- Compares model performance
- Automatically selects the best model
- Serves predictions through a REST API
- Includes frontend visualization
- Runs fully inside Docker containers

---

# Features

## Forecasting Models Implemented

The following forecasting algorithms were implemented and compared:

1. ARIMA / SARIMA
2. Facebook Prophet
3. XGBoost with lag features
4. LSTM Deep Learning Model

---

# Feature Engineering

The system includes advanced time-series feature engineering:

- Lag Features
  - t-1
  - t-7
  - t-30

- Rolling Statistics
  - Rolling Mean
  - Rolling Standard Deviation

- Calendar Features
  - Day of Week
  - Month
  - Quarter
  - Week of Year
  - Weekend Flag

- Holiday Flag Feature

---

# Forecasting Capabilities

The system supports:

- Missing date handling
- Missing value interpolation
- Seasonality detection
- Trend learning
- Multi-state forecasting
- Automatic model selection
- Recursive future forecasting

---

# Tech Stack

## Backend
- Python
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Prophet
- Statsmodels

## Frontend
- React
- Vite
- Recharts
- Axios

## DevOps
- Docker
- Docker Compose

---

# Project Structure

```bash
time-series-forecasting-system/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── schemas.py
│   │   │
│   │   ├── forecasting/
│   │   │   ├── preprocess.py
│   │   │   ├── feature_engineering.py
│   │   │   ├── train.py
│   │   │   ├── evaluate.py
│   │   │   ├── predict.py
│   │   │   │
│   │   │   ├── models/
│   │   │   │   ├── arima_model.py
│   │   │   │   ├── prophet_model.py
│   │   │   │   ├── xgboost_model.py
│   │   │   │   └── lstm_model.py
│   │   │
│   │   ├── saved_models/
│   │   └── data/
│   │       └── sales.xlsx
│   │
│   ├── Dockerfile
│   ├── requirements.txt
│   └── start.sh
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── Dockerfile
│   └── package.json
│
├── docker-compose.yml
└── README.md
```

---

# API Endpoints

## Health Check

GET /health

---

## Forecast Endpoint

POST /forecast

### Request

```json
{
  "state": "Colorado",
  "weeks": 8
}
```

### Response

```json
{
  "state": "Colorado",
  "model_used": "XGBOOST",
  "forecast": [
    12345.67,
    12500.12
  ]
}
```

---

# Docker Setup

## Build and Start

```bash
docker-compose up --build
```

---

# Backend URL

```bash
http://localhost:8000
```

---

# Frontend URL

```bash
http://localhost:5173
```

---

# Conclusion

This project demonstrates a complete end-to-end machine learning forecasting pipeline with:

- Data preprocessing
- Feature engineering
- Multiple forecasting algorithms
- Automated model evaluation
- REST API deployment
- Frontend visualization
- Dockerized infrastructure
