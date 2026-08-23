"""
app.py
------
Streamlit interface for the Email Spam Detector.

Loads the FINAL trained pipeline (spam_detector.pkl) produced by
train_model.py and uses it directly for prediction. No model is trained
inside this app -- it only loads and applies the saved pipeline.

Run:
    streamlit run app.py
"""

import streamlit as st
import joblib
import os

MODEL_PATH = "spam_detector.pkl"

st.set_page_config(page_title="Email Spam Detector", page_icon="📧", layout="centered")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📧 Email Spam Detector")
st.caption("Machine Learning Based Spam Email Classification")
st.divider()

if model is None:
    st.error(
        "Model file 'spam_detector.pkl' was not found. "
        "Run `python train_model.py` first to train and save the model."
    )
    st.stop()

st.subheader("Paste your email/message below")

message = st.text_area(
    label="Email content",
    placeholder="Congratulations! You have won a free prize. Click the link below to claim your reward.",
    height=180,
    label_visibility="collapsed",
)

check_clicked = st.button("🔍 Check Email", use_container_width=True)

st.divider()

if check_clicked:
    if not message.strip():
        st.warning("Please paste an email or message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]

        if prediction == 1:
            confidence = probabilities[1] * 100
            st.error(f"🚨 SPAM EMAIL\n\nConfidence: {confidence:.2f}%")
            st.caption("This message contains patterns commonly associated with spam.")
        else:
            confidence = probabilities[0] * 100
            st.success(f"✅ GENUINE EMAIL\n\nConfidence: {confidence:.2f}%")
            st.caption("This message is classified as genuine by the trained model.")

st.divider()
st.caption("Final model: Word TF-IDF + Character TF-IDF + Logistic Regression")
