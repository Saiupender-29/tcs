import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="TCS Results Prediction", page_icon="📈", layout="wide")

st.title("📈 TCS Quarterly Results Prediction")
st.subheader("Machine Learning using Linear Regression")
st.write("Predict the next quarter financial results of TCS.")

data = pd.DataFrame({
    "Quarter": ["Q1", "Q2", "Q3"],
    "Revenue": [65000, 66000, 67000],
    "Net Profit": [12000, 12500, 13000]
})

st.info(
    "Sample financial data is illustrative, not verified actual TCS results. "
    "Enter actual reported figures before using the prediction."
)

st.sidebar.title("🔍 Dashboard Filters")
st.sidebar.subheader("Quarter Filter")
selected_quarters = st.sidebar.multiselect(
    "Select Quarters",
    options=data["Quarter"].tolist(),
    default=data["Quarter"].tolist()
)

st.sidebar.subheader("Financial Metric")
selected_metrics = st.sidebar.multiselect(
    "Select Metrics",
    ["Revenue", "Net Profit"],
    default=["Revenue", "Net Profit"]
)

st.sidebar.subheader("Revenue Filter")
min_revenue = st.sidebar.number_input(
    "Minimum Revenue (₹ Crore)", min_value=0, value=0, step=1000
)
max_revenue = st.sidebar.number_input(
    "Maximum Revenue (₹ Crore)", min_value=0, value=100000, step=1000
)

st.sidebar.subheader("Net Profit Filter")
min_profit = st.sidebar.number_input(
    "Minimum Net Profit (₹ Crore)", min_value=0, value=0, step=500
)
max_profit = st.sidebar.number_input(
    "Maximum Net Profit (₹ Crore)", min_value=0, value=50000, step=500
)

st.header("1. Previous Three Quarter Results")
st.write("Edit the financial values if required.")
edited_data = st.data_editor(data, num_rows="fixed", use_container_width=True)

if min_revenue > max_revenue:
    st.error("Minimum revenue cannot exceed maximum revenue.")
    st.stop()

if min_profit > max_profit:
    st.error("Minimum profit cannot exceed maximum profit.")
    st.stop()

try:
    numeric_data = edited_data.copy()
    numeric_data["Revenue"] = pd.to_numeric(numeric_data["Revenue"], errors="coerce")
    numeric_data["Net Profit"] = pd.to_numeric(numeric_data["Net Profit"], errors="coerce")
except Exception:
    st.error("Please enter valid numerical values.")
    st.stop()

filtered_data = numeric_data[
    numeric_data["Quarter"].isin(selected_quarters)
    & numeric_data["Revenue"].between(min_revenue, max_revenue)
    & numeric_data["Net Profit"].between(min_profit, max_profit)
]

st.header("2. Filtered Quarterly Data")
if filtered_data.empty:
    st.warning("No quarters match the selected filters.")
else:
    st.dataframe(filtered_data, use_container_width=True)
st.write("Number of matching quarters:", len(filtered_data))

st.divider()
st.header("3. Next Quarter Prediction")

if st.button("🚀 Predict Next Quarter", type="primary"):
    revenue = numeric_data["Revenue"].to_numpy(dtype=float)
    profit = numeric_data["Net Profit"].to_numpy(dtype=float)

    if (
        len(revenue) != 3
        or len(profit) != 3
        or not np.all(np.isfinite(revenue))
        or not np.all(np.isfinite(profit))
        or np.any(revenue <= 0)
        or np.any(profit <= 0)
    ):
        st.error("Enter three valid positive quarterly revenue and profit values.")
        st.stop()

    X = np.array([[1], [2], [3]])
    next_quarter = np.array([[4]])

    revenue_model = LinearRegression().fit(X, revenue)
    profit_model = LinearRegression().fit(X, profit)

    predicted_revenue = float(revenue_model.predict(next_quarter)[0])
    predicted_profit = float(profit_model.predict(next_quarter)[0])

    revenue_growth = ((predicted_revenue - revenue[-1]) / revenue[-1]) * 100
    profit_growth = ((predicted_profit - profit[-1]) / profit[-1]) * 100

    col1, col2 = st.columns(2)
    col1.metric("Predicted Revenue", f"₹{predicted_revenue:,.2f} Cr", f"{revenue_growth:.2f}%")
    col2.metric("Predicted Net Profit", f"₹{predicted_profit:,.2f} Cr", f"{profit_growth:.2f}%")

    result = pd.DataFrame({
        "Quarter": ["Q1", "Q2", "Q3", "Q4 (Predicted)"],
        "Revenue": list(revenue) + [predicted_revenue],
        "Net Profit": list(profit) + [predicted_profit]
    })

    st.divider()
    st.header("4. Financial Result Graphs")

    if "Revenue" in selected_metrics:
        st.subheader("Revenue Analysis")
        fig1, ax1 = plt.subplots(figsize=(9, 4))
        ax1.plot(result["Quarter"], result["Revenue"], marker="o", linewidth=2, label="Revenue")
        ax1.axvline(x=2.5, linestyle="--", label="Prediction Boundary")
        ax1.set_title("TCS Quarterly Revenue")
        ax1.set_xlabel("Quarter")
        ax1.set_ylabel("Revenue (₹ Crore)")
        ax1.legend()
        ax1.grid(True)
        st.pyplot(fig1)
        plt.close(fig1)

    if "Net Profit" in selected_metrics:
        st.subheader("Net Profit Analysis")
        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.plot(result["Quarter"], result["Net Profit"], marker="o", linewidth=2, label="Net Profit")
        ax2.axvline(x=2.5, linestyle="--", label="Prediction Boundary")
        ax2.set_title("TCS Quarterly Net Profit")
        ax2.set_xlabel("Quarter")
        ax2.set_ylabel("Net Profit (₹ Crore)")
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)
        plt.close(fig2)

    st.divider()
    st.header("5. Prediction Report")
    report = result.copy()
    if "Revenue" not in selected_metrics:
        report = report.drop(columns=["Revenue"])
    if "Net Profit" not in selected_metrics:
        report = report.drop(columns=["Net Profit"])
    st.dataframe(report, use_container_width=True)

    csv = report.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download CSV Report",
        data=csv,
        file_name="TCS_Prediction_Report.csv",
        mime="text/csv"
    )

    st.success("Prediction completed successfully!")
    st.warning(
        "The model uses all three entered quarters for prediction, regardless of dashboard filters. "
        "Three observations are insufficient for a reliable financial forecast."
    )

st.divider()
st.caption("TCS Quarterly Results Prediction | Python | Streamlit | Machine Learning")
