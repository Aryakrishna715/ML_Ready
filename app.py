# app.py
import streamlit as st
import pandas as pd
import numpy as np

from diagnosis import load_csv, calculate_diagnostics   # <-- IMPORTANT IMPORT

# --- Page Config ---
st.set_page_config(page_title="ML READY", page_icon="🤖", layout="wide")

# --- Inject CSS for purple theme ---
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(to bottom right, #f3e5f5, #e1bee7); }
    h1, h2, h3, h4, h5 {
        color: #4a148c;
        font-family: 'Times New Roman', serif;
    }
    .stMarkdown p, .stText {
        color: #4a148c;
        font-family: 'Times New Roman', serif;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- UI ---
st.title("ML Ready")
st.write("Upload a CSV — pipeline will run automatically and does cleaning, data modeling and data preprocessing.")

st.markdown("---")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file:
    try:
        # LOAD USING BACKEND FUNCTION
        df = load_csv(uploaded_file)
        st.session_state['uploaded_df'] = df

        # --- CSV Preview ---
        st.subheader("CSV Preview")
        st.dataframe(df.head(10))
        st.write(f"Rows: {df.shape[0]} — Columns: {df.shape[1]}")

        st.markdown("---")

        # --- Pipeline Output ---
        st.subheader("Pipeline Output")

        with st.spinner("Running diagnostics..."):
            diag = calculate_diagnostics(df)   # <-- BACKEND FUNCTION

            st.markdown("*Diagnostics Summary:*")
            st.write(f"- Number of Rows: {diag['num_rows']}")
            st.write(f"- Number of Columns: {diag['num_columns']}")
            st.write(f"- Duplicate Rows: {diag['duplicate_rows']}")

            st.markdown("*Missing Values per Column:*")
            st.json(diag['missing_values'])

            st.markdown("*Outliers per Numeric Column:*")
            st.json(diag['outliers'])

    except Exception as e:
        st.error(f"Could not read uploaded file: {e}")

else:
    st.info("No CSV uploaded yet. Upload a file to run the pipeline automatically.")

st.markdown("---")
st.caption("Unified AI-Powered Data Platform")
