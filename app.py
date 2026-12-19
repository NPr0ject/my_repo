from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"

st.title("Инференс Ridge")
st.caption("Учебный пример регрессии на датасете Diabetes из scikit-learn.")

if not MODEL_PATH.is_file():
    st.info("Сначала обучи модель командой python train.py.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
defaults = bundle["defaults"]

with st.form("features"):
    values = {
        feature: st.number_input(feature, value=float(default), format="%.5f")
        for feature, default in defaults.items()
    }
    submitted = st.form_submit_button("Получить прогноз")

if submitted:
    row = pd.DataFrame([values], columns=list(defaults))
    prediction = bundle["model"].predict(row)[0]
    st.metric("Прогноз", f"{prediction:.2f}")
