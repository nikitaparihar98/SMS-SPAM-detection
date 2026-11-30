import streamlit as st
import joblib
import string

st.set_page_config(
    page_title="SMS Shield",
    page_icon="🛡️",
    layout="wide"
)

# Load trained model
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Custom styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f7fa;
}

.block-container {
    max-width: 1050px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.navbar {
    background: #ffffff;
    padding: 18px 25px;
    border: 1px solid #e5eaf0;
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 45px;
}

.brand {
    font-size: 23px;
    font-weight: 800;
    color: #142c45;
}

.brand span {
    color: #0b9b83;
}

.tag {
    color: #16836f;
    background: #e5f7f1;
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.hero {
    text-align: center;
    margin-bottom: 35px;
}

.hero h1 {
    color: #172f49;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #68798c;
    font-size: 16px;
}

.panel {
    background: white;
    border: 1px solid #e5eaf0;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 20px;
}

.panel-title {
    color: #172f49;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 8px;
}

.muted {
    color: #78899b;
    font-size: 13px;
}

.result {
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    margin-top: 20px;
}

.spam {
    background: #fff0ef;
    border: 1px solid #ffc9c5;
    color: #c0392b;
}

.ham {
    background: #e9f8f1;
    border: 1px solid #bcebd5;
    color: #13845f;
}

.result h2 {
    font-size: 25px;
    font-weight: 800;
}

.footer {
    text-align: center;
    color: #8996a5;
    font-size: 12px;
    padding: 25px;
}

div.stButton > button {
    border-radius: 9px;
    min-height: 43px;
    font-weight: 600;
}

div.stButton > button[kind="primary"] {
    background: #087f70;
    border: none;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background: #06695d;
}

</style>
""", unsafe_allow_html=True)


# Navigation header
st.markdown("""
<div class="navbar">
    <div class="brand">🛡️ SMS<span>Shield</span></div>
    <div class="tag">● MESSAGE PROTECTION</div>
</div>
""", unsafe_allow_html=True)


# Hero section
st.markdown("""
<div class="hero">
    <h1>Know What's Safe.</h1>
    <p>Check suspicious messages before they put your privacy at risk.</p>
</div>
""", unsafe_allow_html=True)


# Main input panel
st.markdown("""
<div class="panel">
    <div class="panel-title">Message Scanner</div>
    <div class="muted">Paste an SMS message below to check whether it is spam or legitimate.</div>
</div>
""", unsafe_allow_html=True)

# Sample messages
st.markdown("**Try a sample message**")

col1, col2, col3 = st.columns(3)

if "message" not in st.session_state:
    st.session_state.message = ""

with col1:
    if st.button("✉️ Normal SMS", use_container_width=True):
        st.session_state.message = "Hey, are we meeting tomorrow at college?"

with col2:
    if st.button("⚠️ Suspicious SMS", use_container_width=True):
        st.session_state.message = "Congratulations! You have won a free prize. Call now to claim your reward!"

with col3:
    if st.button("📦 Delivery SMS", use_container_width=True):
        st.session_state.message = "Your parcel has been delivered successfully. Thank you!"

message = st.text_area(
    "Your SMS message",
    key="message",
    height=160,
    placeholder="Paste or type your SMS message here..."
)

col1, col2 = st.columns([3, 1])

with col1:
    check = st.button("🔍  Analyse Message", type="primary", use_container_width=True)

with col2:
    clear = st.button("✕  Clear", use_container_width=True)

if clear:
    st.session_state.message = ""
    st.session_state.pop("prediction_result", None)
    st.rerun()


# Prediction
if check:
    if not message.strip():
        st.warning("Please enter a message before analysing.")

    else:
        cleaned_message = message.lower()
        cleaned_message = cleaned_message.translate(
            str.maketrans("", "", string.punctuation)
        )

        message_vector = tfidf.transform([cleaned_message])
        prediction = model.predict(message_vector)

        st.session_state.prediction_result = int(prediction[0])

if "prediction_result" in st.session_state:
    prediction = st.session_state.prediction_result

    if prediction == 1:
        st.markdown("""
        <div class="result spam">
            <h2>⚠️ Spam Message Detected</h2>
            <p>This message has been classified as potentially unwanted or fraudulent.</p>
            <b>Stay alert. Avoid clicking suspicious links.</b>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="result ham">
            <h2>✓ Legitimate Message (Ham)</h2>
            <p>This message has been classified as a normal SMS.</p>
            <b>No spam indicators were detected by the model.</b>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Prediction generated using the trained Support Vector Machine model.")


# About section
st.markdown("---")

with st.expander("About SMS Shield"):
    st.write("""
    SMS Shield is a machine learning-based SMS classification application.

    **Model:** Support Vector Machine (SVM)

    **Feature Extraction:** TF-IDF Vectorization

    **Dataset:** UCI SMS Spam Collection

    **Test Accuracy:** Approximately 98%

    The application classifies messages into two categories:
    - Ham: Normal SMS messages
    - Spam: Unwanted or potentially fraudulent messages
    """)

st.markdown("""
<div class="footer">
    SMS Shield · Built with Python, Streamlit & Machine Learning<br>
    Academic Project · Applied Predictive Analysis
</div>
""", unsafe_allow_html=True)