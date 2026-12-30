# TCS Quarterly Results Prediction (Updated with Filters)

This Streamlit project predicts the next quarter's TCS revenue and net profit using
Linear Regression trained on the three entered quarterly observations.

## Features
- Quarter selection filter
- Financial metric filter (Revenue / Net Profit)
- Revenue minimum and maximum filters
- Net profit minimum and maximum filters
- Next-quarter revenue and net profit prediction
- Interactive line charts
- CSV prediction report download

## Install
Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically.

## Important
The default values in the app are illustrative sample data, not verified actual TCS
financial results. Replace them with actual reported figures. A model trained on only
three observations is a basic classroom demonstration and is not a reliable financial
forecast. Dashboard filters change displayed data and charts; the model still uses
all three entered quarters.
