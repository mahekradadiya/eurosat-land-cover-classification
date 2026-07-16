import streamlit as st
import requests

st.title("🌍 Land Cover Classification")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg","jpeg","png"]
)

if uploaded_file:

    st.image(uploaded_file)

    if st.button("Predict"):

        files = {
            "file": uploaded_file.getvalue()
        }

        response = requests.post(
            "http://127.0.0.1:8000/predict",
            files=files
        )

        result = response.json()

        st.success(result["prediction"])

        st.metric(
            "Confidence",
            f"{result['confidence']*100:.2f}%"
        )