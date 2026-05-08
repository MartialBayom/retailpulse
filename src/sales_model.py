import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error


def generate_retail_sales(days=365):
    dates = pd.date_range('2023-01-01', periods=days, freq='D')
    store = np.random.choice(['magasin A','magasin B','magasin C'], size=days)
    data = pd.DataFrame({
        'ds': dates,
        'y': np.random.poisson(300, days) + np.sin(np.arange(days) * 2 * np.pi / 30) * 50,
        'store': store
    })
    data['y'] = data['y'].clip(0)
    return data


def train_prophet(data: pd.DataFrame):
    model = Prophet()
    model.fit(data[['ds','y']])
    return model


def forecast_sales(model: Prophet, periods=30):
    future = model.make_future_dataframe(periods=periods)
    return model.predict(future)


def detect_anomalies(data: pd.DataFrame):
    iso = IsolationForest(contamination=0.05, random_state=42)
    data['anomaly_score'] = iso.fit_predict(data[['y']])
    data['anomaly'] = data['anomaly_score'] == -1
    return data


def evaluate_forecast(train: pd.DataFrame, test: pd.DataFrame):
    model = Prophet()
    model.fit(train[['ds','y']])
    pred = model.predict(test[['ds']])
    mae = mean_absolute_error(test['y'], pred['yhat'])
    return mae