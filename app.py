import streamlit as st
import pandas as pd
import joblib

# ==========================
# Load model dan scaler
# ==========================
model = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Aplikasi Clustering Data Kredit")

st.write("Masukkan data nasabah di bawah ini")

# ==========================
# Input User
# ==========================

age = st.number_input("Age", min_value=18, max_value=100, value=30)

sex = st.selectbox(
    "Sex",
    ["male", "female"]
)

job = st.selectbox(
    "Job",
    [0,1,2,3]
)

housing = st.selectbox(
    "Housing",
    ["own","rent","free"]
)

saving = st.selectbox(
    "Saving accounts",
    ["Unknown","little","moderate","rich"]
)

checking = st.selectbox(
    "Checking account",
    ["Unknown","little","moderate","rich"]
)

credit = st.number_input(
    "Credit amount",
    min_value=100,
    value=1000
)

duration = st.number_input(
    "Duration",
    min_value=1,
    value=12
)

purpose = st.selectbox(
    "Purpose",
    [
        "radio/TV",
        "education",
        "furniture/equipment",
        "car",
        "business",
        "domestic appliances",
        "repairs",
        "vacation/others"
    ]
)

# ==========================
# Manual Encoding
# ==========================

sex_map = {
    "female":0,
    "male":1
}

housing_map = {
    "free":0,
    "own":1,
    "rent":2
}

saving_map = {
    "Unknown":0,
    "little":1,
    "moderate":2,
    "rich":3
}

checking_map = {
    "Unknown":0,
    "little":1,
    "moderate":2,
    "rich":3
}

purpose_map = {
    "car":1,
    "education":3,
    "furniture/equipment":4,
    "radio/TV":5,
    "business":0,
    "domestic appliances":2,
    "repairs":6,
    "vacation/others":7
}

# ==========================
# Prediksi
# ==========================

if st.button("Prediksi Cluster"):

    data = pd.DataFrame([[
        age,
        sex_map[sex],
        job,
        housing_map[housing],
        saving_map[saving],
        checking_map[checking],
        credit,
        duration,
        purpose_map[purpose]
    ]],
    columns=[
        "Age",
        "Sex",
        "Job",
        "Housing",
        "Saving accounts",
        "Checking account",
        "Credit amount",
        "Duration",
        "Purpose"
    ])

    data_scaled = scaler.transform(data)

    hasil = model.predict(data_scaled)

    st.success(f"Hasil Cluster : {hasil[0]}")