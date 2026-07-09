import streamlit as st
import requests

st.title("Speech Commands")

uploaded_audio = st.file_uploader("Аудио тандаңыз",type=["wav"])
if uploaded_audio is not None:
    st.audio(uploaded_audio)
    if st.button("Болжолдоо"):
        files = {
            "audio": (uploaded_audio.name, uploaded_audio.getvalue(), uploaded_audio.type)
        }
        try:
            response = requests.post("http://127.0.0.1:8067/predict",files=files, timeout=20)
            if response.status_code == 200:
                answer = response.json()["answer"]
                st.success(f"Модель ушундай деп ойлойт: {answer}")
            else:
                st.error(response.text)
        except Exception as e:
            st.error(f"Ката: {e}")