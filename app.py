import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Loan Risk Dashboard", layout="wide")

st.title("📊 Loan Default Risk Dashboard")

# -----------------------------
# Load data
# -----------------------------
risk_df = pd.read_csv("risk_scored_applications.csv")
importance_df = pd.read_csv("top_feature_importance.csv")

# -----------------------------
# Executive KPIs
# -----------------------------
st.subheader("📌 Executive Summary")

total_apps = len(risk_df)
high_risk = (risk_df["risk_band"] == "High").sum()
medium_risk = (risk_df["risk_band"] == "Medium").sum()
low_risk = (risk_df["risk_band"] == "Low").sum()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Applications", total_apps)
col2.metric("High Risk", high_risk)
col3.metric("Medium Risk", medium_risk)
col4.metric("Low Risk", low_risk)

st.divider()

# -----------------------------
# Risk Distribution
# -----------------------------
st.subheader("📈 Risk Distribution")

fig1, ax1 = plt.subplots()
ax1.hist(risk_df["default_probability"], bins=20)
ax1.set_xlabel("Default Probability")
ax1.set_ylabel("Count")
ax1.set_title("Distribution of Default Risk")
plt.tight_layout()
st.pyplot(fig1)

st.divider()

# -----------------------------
# Risk Band Breakdown
# -----------------------------
st.subheader("🧮 Risk Band Breakdown")

risk_counts = risk_df["risk_band"].value_counts()

fig2, ax2 = plt.subplots()
ax2.bar(risk_counts.index, risk_counts.values)
ax2.set_xlabel("Risk Band")
ax2.set_ylabel("Number of Applications")
ax2.set_title("Applications by Risk Band")
plt.tight_layout()
st.pyplot(fig2)

st.divider()

# -----------------------------
# Top Risk Drivers
# -----------------------------
st.subheader("⚠️ Top Risk Drivers")

top_features = importance_df.head(10)

fig3, ax3 = plt.subplots(figsize=(8, 5))
ax3.barh(top_features["feature"], top_features["importance"])
ax3.invert_yaxis()
ax3.set_xlabel("Importance Score")
ax3.set_title("Top Factors Influencing Default Risk")
plt.tight_layout()
st.pyplot(fig3)

st.divider()

# -----------------------------
# Flagged Applications Table
# -----------------------------
st.subheader("🚩 Flagged Applications")

risk_filter = st.selectbox(
    "Select Risk Level",
    ["High", "Medium", "Low"]
)

filtered_df = risk_df[risk_df["risk_band"] == risk_filter]

st.dataframe(
    filtered_df[
        ["application_id", "default_probability", "risk_band"]
    ],
    use_container_width=True
)

st.caption("⚠️ Predictions are risk indicators, not final decisions.")

# python -m streamlit run app.py  