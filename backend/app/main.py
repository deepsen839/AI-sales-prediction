from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import (
    ForecastRequest,
    ForecastResponse
)

from app.forecasting.predict import (
    predict_sales
)

app = FastAPI(
    title="Time Series Forecasting API",
    description="Forecast next 8 weeks sales for each state",
    version="1.0.0"
)

# ==========================================
# CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# Health Check
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Forecasting API Running"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }

# ==========================================
# Forecast Endpoint
# ==========================================

@app.post(
    "/forecast",
    response_model=ForecastResponse
)
def forecast_sales(request: ForecastRequest):

    result = predict_sales(
        state=request.state,
        weeks=request.weeks
    )

    return result

# ==========================================
# Available Routes
# ==========================================

@app.get("/routes")
def get_routes():

    routes = []

    for route in app.routes:

        routes.append({
            "path": route.path,
            "name": route.name,
            "methods": list(route.methods)
        })

    return routes