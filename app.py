
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Electricity Forecasting & Anomaly Detection",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Electricity Load Forecasting & Anomaly Detection")
st.write("Predict electricity consumption and identify unusual usage patterns.")

# Sidebar
st.sidebar.header("Settings")
forecast_days = st.sidebar.slider(
    "Forecast Days", 1, 30, 7
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Electricity CSV",
    type=["csv"]
)

# Sample dataset
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    np.random.seed(42)

    dates = pd.date_range(
        start="2025-01-01",
        periods=500,
        freq="h"
    )

    load = (
        100
        + 20 * np.sin(np.arange(500) * 2 * np.pi / 24)
        + np.random.normal(0, 5, 500)
    )

    load[100] = 180
    load[250] = 190

    df = pd.DataFrame({
        "Date": dates,
        "Load": load
    })

# Data preprocessing
if "Date" not in df.columns or "Load" not in df.columns:
    st.error("CSV must contain Date and Load columns.")
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Load"] = pd.to_numeric(df["Load"], errors="coerce")

df = df.dropna(subset=["Date", "Load"])
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 30:
    st.error("Please upload at least 30 valid records.")
    st.stop()

# Feature engineering
df["Hour"] = df["Date"].dt.hour
df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek

features = ["Hour", "Day", "Month", "DayOfWeek"]

X = df[features]
y = df["Load"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

# Forecast future load
last_date = df["Date"].max()

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(hours=1),
    periods=forecast_days * 24,
    freq="h"
)

future_df = pd.DataFrame({
    "Date": future_dates
})

future_df["Hour"] = future_df["Date"].dt.hour
future_df["Day"] = future_df["Date"].dt.day
future_df["Month"] = future_df["Date"].dt.month
future_df["DayOfWeek"] = future_df["Date"].dt.dayofweek

future_predictions = model.predict(future_df[features])

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Load": future_predictions
})

# Anomaly detection
iso_model = IsolationForest(
    contamination=0.05,
    random_state=42
)

df["Anomaly"] = iso_model.fit_predict(df[["Load"]])

df["Status"] = df["Anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

def recommend_action(row):
    if row["Status"] == "Anomaly":
        return "Check unusual electricity consumption"
    return "Normal consumption - No action required"

df["Action"] = df.apply(recommend_action, axis=1)

# Dashboard metrics
st.subheader("📊 Electricity Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", len(df))
col2.metric("Average Load", f"{df['Load'].mean():.2f}")
col3.metric("Anomalies", int((df["Status"] == "Anomaly").sum()))
col4.metric("Forecast Days", forecast_days)

# Actual load chart
st.subheader("📈 Electricity Consumption")

fig = px.line(
    df,
    x="Date",
    y="Load",
    title="Historical Electricity Load"
)

st.plotly_chart(fig, use_container_width=True)

# Forecast chart
st.subheader("🔮 Electricity Load Forecast")

fig2 = px.line(
    forecast_df,
    x="Date",
    y="Predicted Load",
    title="Future Electricity Load Prediction"
)

st.plotly_chart(fig2, use_container_width=True)

# Anomaly visualization
st.subheader("🚨 Anomaly Detection")

fig3 = px.scatter(
    df,
    x="Date",
    y="Load",
    color="Status",
    hover_data=["Action"],
    title="Normal vs Anomalous Electricity Consumption"
)

st.plotly_chart(fig3, use_container_width=True)

# Anomaly table
st.subheader("⚠️ Detected Anomalies")

anomalies = df[df["Status"] == "Anomaly"]

if not anomalies.empty:
    anomaly_table = anomalies[[
        "Date",
        "Load",
        "Status",
        "Action"
    ]].rename(columns={
        "Action": "Recommendation / Action"
    })

    st.dataframe(
        anomaly_table,
        use_container_width=True
    )
else:
    st.success("No anomalies detected.")

# Model performance
st.subheader("🤖 Model Performance")

col1, col2 = st.columns(2)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")

# Forecast download
st.subheader("📥 Download Forecast")

csv = forecast_df.to_csv(index=False)

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name="electricity_forecast.csv",
    mime="text/csv"
)

st.success("Electricity Forecasting & Anomaly Detection completed!")
