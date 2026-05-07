from fastapi import FastAPI

app = FastAPI()

# --------------------------------
# HOME ROUTE
# --------------------------------

@app.get("/")
def home():

    return {
        "message": "Forecasting API Running Successfully"
    }

# --------------------------------
# FORECAST ROUTE
# --------------------------------

@app.get("/forecast")
def forecast():

    return {
        "best_model": "XGBoost",

        "forecast": [
            1000000,
            1200000,
            1300000,
            1250000,
            1400000,
            1500000,
            1600000,
            1700000
        ]
    }