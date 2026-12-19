from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"

st.set_page_config(page_title="MLBD", layout="wide")
page = st.sidebar.radio("Страница", ["Главная", "Графики", "Инференс"])

if page == "Главная":
    st.title("Привет! Это демо MLBD")
    st.write("На странице «Графики» можно изучить данные и ошибки регрессии. "
             "На странице «Инференс» можно сравнить прогнозы моделей для одной строки.")

elif page == "Графики":
    st.title("Графики")
    for filename, caption in [
        ("eda.png", "Распределение цели, связь с BMI и корреляции"),
        ("residuals.png", "Факт, прогноз и остатки Ridge"),
    ]:
        path = ARTIFACTS / filename
        if path.is_file():
            st.image(path, caption=caption)
        else:
            st.info(f"Сохрани {filename} в artifacts/ или запусти python train.py.")

else:
    st.title("Инференс")
    if not MODEL_PATH.is_file():
        st.info("Сначала сохрани модели из ноутбука или запусти python train.py.")
        st.stop()

    bundle = joblib.load(MODEL_PATH)
    if "models" not in bundle:
        st.info("Это сохранение старого формата. Запусти python train.py ещё раз.")
        st.stop()
    defaults = bundle["defaults"]

    st.write("Измени значения признаков и нажми «Получить прогноз». "
             "Начальные значения — медианы обучающей выборки.")
    with st.form("features"):
        values = {
            feature: st.number_input(feature, value=float(default), format="%.5f")
            for feature, default in defaults.items()
        }
        submitted = st.form_submit_button("Получить прогноз")

    if submitted:
        row = pd.DataFrame([values], columns=list(defaults))
        results = [
            {"Модель": name, "Прогноз": model.predict(row)[0]}
            for name, model in bundle["models"].items()
        ]
        st.dataframe(pd.DataFrame(results), hide_index=True)
