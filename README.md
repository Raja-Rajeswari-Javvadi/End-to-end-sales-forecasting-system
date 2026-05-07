# End-to-End Time Series Forecasting System with API

## Project Overview
This project is a production-ready forecasting system built using multiple machine learning and deep learning models to forecast future sales.

The system:
- Trains multiple forecasting models
- Compares model performance
- Automatically selects the best model
- Serves predictions through REST API using FastAPI

---

## Models Implemented
1. XGBoost
2. Facebook Prophet
3. SARIMA
4. LSTM

---

## Feature Engineering
The following features were created:
- Lag Features (t-1, t-7, t-30)
- Rolling Mean
- Rolling Standard Deviation
- Month Feature
- Year Feature
- Day of Week Feature

---

## Technologies Used
- Python
- Pandas
- XGBoost
- Prophet
- TensorFlow/Keras
- Statsmodels
- FastAPI
- Matplotlib

---

## API Endpoints

### Home Endpoint
GET /

### Forecast Endpoint
GET /forecast

---

## Best Model
XGBoost achieved the best MAE score among all implemented models.

---

## Forecast Visualizations
Forecast graphs for all models are available inside the outputs/ folder.

---

## How to Run

### Install dependencies
pip install -r requirements.txt

### Run API
uvicorn api.app:app --reload

### Open Swagger UI
http://127.0.0.1:8000/docs

## Project Screenshots

### Swagger API Documentation
![Swagger UI](assets/swagger_ui.png)

### XGBoost Forecasting
![XGBoost Forecast](assets/xgboost_forecast.png)

### LSTM Forecasting
![LSTM Forecast](assets/lstm_forecast.png)