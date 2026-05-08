import streamlit as st
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.sales_model import generate_retail_sales, train_prophet, forecast_sales, detect_anomalies, evaluate_forecast
import plotly.express as px

st.title("RetailPulse - Ventes Retail")

@st.cache_data
def load_data():
    return generate_retail_sales()

data = load_data()

st.header("Ventes historiques")
fig = px.line(data, x='ds', y='y', color='store', title='Ventes par magasin')
st.plotly_chart(fig)

model = train_prophet(data)
forecast = forecast_sales(model, 30)

st.header("Prévisions")
fig2 = px.line(forecast, x='ds', y='yhat', title='Prévisions de ventes')
st.plotly_chart(fig2)

score = evaluate_forecast(data.iloc[:-60], data.iloc[-60:])
st.metric("MAE", f"{score:.2f}")

data = detect_anomalies(data)
fig3 = px.scatter(data, x='ds', y='y', color='anomaly', title='Anomalies de ventes')
st.plotly_chart(fig3)