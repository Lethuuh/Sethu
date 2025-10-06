# streamlit_app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gdown

st.set_page_config(page_title="South Africa Crime Dashboard", layout="wide")

# --- Google Drive File IDs ---
FILE_IDS = {
    "df_imputed": "YOUR_DF_IMPUTED_FILE_ID",
    "predictions": "YOUR_PREDICTIONS_FILE_ID",
    "forecast": "YOUR_FORECAST_FILE_ID"
}

# --- Download and Load Data ---
@st.cache_data
def load_csv_from_drive(file_id, filename):
    gdown.download(f"https://drive.google.com/uc?id={file_id}", filename, quiet=True)
    return pd.read_csv(filename)

df = load_csv_from_drive(FILE_IDS["df_imputed"], "df_imputed.csv")
pred_df = load_csv_from_drive(FILE_IDS["predictions"], "predictions.csv")
forecast = load_csv_from_drive(FILE_IDS["forecast"], "forecast.csv")

years = [col for col in df.columns if '-' in col]

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["📊 EDA", "🧠 Classification", "🔮 Forecasting"])

# --- TAB 1: EDA ---
with tab1:
    st.header("Exploratory Data Analysis")
    st.dataframe(df.head())

    st.subheader("Total Crimes per Year")
    total_crimes_per_year = df[years].sum()
    fig1, ax1 = plt.subplots()
    sns.lineplot(x=years, y=total_crimes_per_year, marker='o', ax=ax1)
    ax1.set_xticklabels(years, rotation=45)
    st.pyplot(fig1)

    st.subheader("Total Crimes by Province")
    province_crimes = df.groupby('Province')[years].sum().sum(axis=1).sort_values(ascending=False)
    fig2, ax2 = plt.subplots()
    sns.barplot(x=province_crimes.values, y=province_crimes.index, ax=ax2)
    st.pyplot(fig2)

# --- TAB 2: Classification ---
with tab2:
    st.header("Crime Level Classification")
    st.write("Model predictions for High vs Low crime zones")

    st.dataframe(pred_df.head())

    st.subheader("Misclassified Stations")
    misclassified = pred_df[pred_df['Actual'] != pred_df['Predicted']]
    st.write(f"Total misclassified: {len(misclassified)}")
    st.dataframe(misclassified)

# --- TAB 3: Forecasting ---
with tab3:
    st.header("Crime Forecasting with Prophet")
    st.write("Forecasted total crimes for the next 5 years")

    forecast['ds'] = pd.to_datetime(forecast['ds'])
    fig3, ax3 = plt.subplots()
    sns.lineplot(data=forecast, x='ds', y='yhat', marker='o', ax=ax3)
    ax3.set_title("Forecasted Crime Counts")
    ax3.set_xlabel("Year")
    ax3.set_ylabel("Predicted Crimes")
    st.pyplot(fig3)