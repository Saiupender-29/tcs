
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob

st.set_page_config(
    page_title="Sales Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Sentiment Analysis Dashboard")
st.write("Analyze customer reviews and sales performance.")

# Sample sales dataset
data = {
    "Product": [
        "Laptop", "Mobile", "Headphones", "Tablet",
        "Laptop", "Mobile", "Headphones", "Tablet",
        "Laptop", "Mobile"
    ],
    "Sales": [
        50000, 30000, 5000, 20000,
        45000, 25000, 6000, 18000,
        55000, 28000
    ],
    "Quantity": [5, 10, 20, 8, 4, 12, 15, 6, 7, 9],
    "Review": [
        "Excellent product, very happy",
        "Good quality and fast delivery",
        "Very poor sound quality",
        "Amazing product and performance",
        "Not satisfied with the product",
        "Excellent mobile, worth buying",
        "Bad quality and disappointing",
        "Average product, okay",
        "Very good laptop",
        "Worst experience, not recommended"
    ]
}

df = pd.DataFrame(data)

# Sentiment analysis function
def analyze_sentiment(review):
    polarity = TextBlob(review).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Review"].apply(analyze_sentiment)

# Sidebar
st.sidebar.header("Dashboard Menu")

option = st.sidebar.selectbox(
    "Choose Analysis",
    ["Dataset", "Sentiment Analysis", "Sales Analysis"]
)

# Dataset section
if option == "Dataset":

    st.subheader("Sample Sales Dataset")

    st.dataframe(df, use_container_width=True)

    st.write("Total Sales:", df["Sales"].sum())
    st.write("Total Quantity Sold:", df["Quantity"].sum())

# Sentiment analysis section
elif option == "Sentiment Analysis":

    st.subheader("Customer Sentiment Analysis")

    st.dataframe(
        df[["Product", "Review", "Sentiment"]],
        use_container_width=True
    )

    sentiment_count = df["Sentiment"].value_counts()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Positive Reviews",
        sentiment_count.get("Positive", 0)
    )

    col2.metric(
        "Negative Reviews",
        sentiment_count.get("Negative", 0)
    )

    col3.metric(
        "Neutral Reviews",
        sentiment_count.get("Neutral", 0)
    )

    st.subheader("Sentiment Distribution")

    fig, ax = plt.subplots()

    sentiment_count.plot(
        kind="bar",
        color=["green", "red", "gray"],
        ax=ax
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")

    st.pyplot(fig)

    st.subheader("Enter Your Own Customer Review")

    review = st.text_area("Enter Review")

    if st.button("Analyze Sentiment"):

        if review.strip():

            result = analyze_sentiment(review)

            st.success("Sentiment: " + result)

        else:
            st.warning("Please enter a review.")

# Sales analysis section
elif option == "Sales Analysis":

    st.subheader("Product Sales Analysis")

    st.dataframe(
        df[["Product", "Sales", "Quantity"]],
        use_container_width=True
    )

    total_sales = df["Sales"].sum()

    st.metric("Total Sales Amount", f"₹{total_sales:,}")

    st.subheader("Sales by Product")

    sales_data = df.groupby("Product")["Sales"].sum()

    fig, ax = plt.subplots()

    sales_data.plot(
        kind="bar",
        color="skyblue",
        ax=ax
    )

    ax.set_xlabel("Product")
    ax.set_ylabel("Sales Amount (₹)")

    st.pyplot(fig)

    st.subheader("Sales vs Quantity")

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=df,
        x="Quantity",
        y="Sales",
        hue="Product",
        ax=ax
    )

    st.pyplot(fig)

st.sidebar.success("Sentiment Analysis Project")
