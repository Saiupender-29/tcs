
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Page Configuration
st.set_page_config(
    page_title="Advanced Time Series Analysis",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Advanced Time Series Analysis")
st.subheader("Sales Prediction using Machine Learning")

# Sample Dataset
data = {
    "Date": pd.date_range(
        start="2025-01-01",
        periods=36,
        freq="MS"
    ),
    "Sales": [
        200, 250, 230, 300, 350, 330,
        400, 450, 420, 500, 550, 600,
        580, 620, 650, 700, 680, 750,
        800, 850, 820, 900, 950, 1000,
        980, 1050, 1100, 1150, 1200, 1180,
        1250, 1300, 1350, 1400, 1450, 1500
    ]
}

df = pd.DataFrame(data)

# Create Features
df["Month"] = np.arange(1, len(df) + 1)
df["Year"] = df["Date"].dt.year
df["Month_Name"] = df["Date"].dt.month_name()
df["Quarter"] = df["Date"].dt.quarter

# Sidebar Filters
st.sidebar.header("⚙️ Advanced Filters")

# Date Filter
start_date = st.sidebar.date_input(
    "Start Date",
    value=df["Date"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    value=df["Date"].max().date()
)

if start_date > end_date:
    st.error("Start date cannot be after end date.")
    st.stop()

# Sales Range Filter
min_sales = int(df["Sales"].min())
max_sales = int(df["Sales"].max())

sales_range = st.sidebar.slider(
    "Select Sales Range",
    min_value=min_sales,
    max_value=max_sales,
    value=(min_sales, max_sales)
)

# Month Filter
selected_months = st.sidebar.multiselect(
    "Select Months",
    options=list(range(1, 13)),
    default=list(range(1, 13))
)

# Quarter Filter
selected_quarters = st.sidebar.multiselect(
    "Select Quarters",
    options=[1, 2, 3, 4],
    default=[1, 2, 3, 4]
)

# Filter Dataset
filtered_df = df[
    (df["Date"].dt.date >= start_date) &
    (df["Date"].dt.date <= end_date) &
    (df["Sales"].between(sales_range[0], sales_range[1])) &
    (df["Date"].dt.month.isin(selected_months)) &
    (df["Quarter"].isin(selected_quarters))
].copy()

st.subheader("1. Filtered Sales Dataset")

if len(filtered_df) < 3:
    st.warning("Please select at least 3 records to train the model.")
    st.stop()

st.dataframe(
    filtered_df,
    use_container_width=True
)

# Summary Metrics
st.subheader("2. Sales Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"{filtered_df['Sales'].sum():,.0f}")
col2.metric("Average Sales", f"{filtered_df['Sales'].mean():,.2f}")
col3.metric("Maximum Sales", f"{filtered_df['Sales'].max():,.0f}")
col4.metric("Minimum Sales", f"{filtered_df['Sales'].min():,.0f}")

# Model Selection
st.sidebar.header("🤖 Machine Learning Settings")

model_name = st.sidebar.selectbox(
    "Select ML Model",
    ["Linear Regression", "Random Forest"]
)

# Prepare Data
X = filtered_df[["Month"]]
y = filtered_df["Sales"]

# Train Model
if model_name == "Linear Regression":
    model = LinearRegression()
else:
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

model.fit(X, y)

# Predictions
filtered_df["Predicted Sales"] = model.predict(X)

# Model Evaluation
mse = mean_squared_error(
    y, filtered_df["Predicted Sales"]
)

rmse = np.sqrt(mse)

mae = mean_absolute_error(
    y, filtered_df["Predicted Sales"]
)

r2 = r2_score(
    y, filtered_df["Predicted Sales"]
)

st.subheader("3. Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("MSE", f"{mse:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric("MAE", f"{mae:.2f}")
col4.metric("R² Score", f"{r2:.3f}")

# Actual vs Predicted Graph
st.subheader("4. Actual vs Predicted Sales")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered_df["Date"],
    filtered_df["Sales"],
    marker="o",
    label="Actual Sales"
)

ax.plot(
    filtered_df["Date"],
    filtered_df["Predicted Sales"],
    marker="x",
    linestyle="--",
    label="Predicted Sales"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Actual vs Predicted Sales")
ax.legend()
ax.grid(True)

plt.xticks(rotation=45)
st.pyplot(fig)
plt.close(fig)

# Monthly Analysis
st.subheader("5. Monthly Sales Analysis")

monthly_sales = filtered_df.groupby(
    filtered_df["Date"].dt.month
)["Sales"].sum()

fig2, ax2 = plt.subplots(figsize=(12, 5))

ax2.bar(
    monthly_sales.index,
    monthly_sales.values
)

ax2.set_xlabel("Month Number")
ax2.set_ylabel("Total Sales")
ax2.set_title("Monthly Sales Comparison")
ax2.grid(axis="y")

st.pyplot(fig2)
plt.close(fig2)

# Future Prediction
st.subheader("6. Future Sales Forecast")

future_months = st.slider(
    "Select Future Months",
    min_value=1,
    max_value=12,
    value=3
)

last_month = len(df)

future_X = pd.DataFrame({
    "Month": np.arange(
        last_month + 1,
        last_month + future_months + 1
    )
})

future_predictions = model.predict(future_X)

future_dates = pd.date_range(
    start=df["Date"].iloc[-1] + pd.offsets.MonthBegin(1),
    periods=future_months,
    freq="MS"
)

future_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": future_predictions
})

st.dataframe(
    future_df,
    use_container_width=True
)

# Forecast Graph
st.subheader("7. Future Sales Forecast")

fig3, ax3 = plt.subplots(figsize=(12, 5))

ax3.plot(
    filtered_df["Date"],
    filtered_df["Sales"],
    marker="o",
    label="Historical Sales"
)

ax3.plot(
    future_df["Date"],
    future_df["Predicted Sales"],
    marker="x",
    linestyle="--",
    label="Future Prediction"
)

ax3.set_xlabel("Date")
ax3.set_ylabel("Sales")
ax3.set_title("Future Sales Prediction")
ax3.legend()
ax3.grid(True)

plt.xticks(rotation=45)
st.pyplot(fig3)
plt.close(fig3)

# Download Dataset
st.subheader("8. Download Reports")

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Sales CSV",
    data=csv,
    file_name="sales_analysis.csv",
    mime="text/csv"
)

forecast_csv = future_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Future Forecast CSV",
    data=forecast_csv,
    file_name="future_sales_forecast.csv",
    mime="text/csv"
)

st.success("Advanced Time Series Analysis Completed Successfully!")
