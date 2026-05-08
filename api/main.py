from fastapi import FastAPI
from pydantic import BaseModel
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.sales_model import generate_retail_sales, train_prophet, forecast_sales, detect_anomalies

app = FastAPI(title="RetailPulse API")

class ForecastRequest(BaseModel):
    periods: int = 30

@app.get("/")
def root():
    return {"message": "RetailPulse API"}

@app.post("/forecast")
def forecast(request: ForecastRequest):
    data = generate_retail_sales()
    model = train_prophet(data)
    forecast_data = forecast_sales(model, request.periods)
    return forecast_data[['ds','yhat']].to_dict('records')

@app.get("/anomalies")
def anomalies():
    data = generate_retail_sales()
    data = detect_anomalies(data)
    return data[data['anomaly']].to_dict('records')