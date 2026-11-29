
import streamlit as st
import joblib
import string

st.set_page_config(
    page_title="SMS Shield | Spam Detector",
    page_icon="🛡️",
    layout="wide"
)

model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #10152b, #191d3b);
    color: white;
}

header {
    background: transparent !important;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    color: white !important;
}

.hero {
    text-align: center;
    padding: 35px 15px 20px 15px;
}

.hero h1 {
    font-size: 46px;
    font-weight: 800;
    margin-bottom: 8px;
    color: #ffffff !important;
}

.hero p {
    font-size: 17px;
    color: #b9c2df !important;
}

.tag {
    display: inline-block;
    background: #29264e;
    color: #c4b5fd;
    padding: 7px 16px;
    border-radius: 25px;
    font-size: 13px;
    margin-bottom: 15px;
}

.metric-card {
    background: #222746;
    border: 1px solid #383e65;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    margin-bottom: 15px;
}

.metric-card h2 {
    color: #b9a5ff !important;
    font-size: 29px;
    margin: 0;
}

.metric-card p {
    color: #c5cbe0 !important;
    font-size: 13px;
    margin: 5px 0 0 0;
}

.input-card {
    background: #222746;
    border: 1px solid #383e65;
    padding: 28px;
    border-radius: 18px;
    margin-top: 20px;
}

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #172033 !important;
    border: 2px solid #aaa0ef !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

.stTextArea textarea::placeholder {
    color: #697386 !important;
}

.stButton button {
    background: linear-gradient(90deg, #7958ed, #a36af5);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
}

.stButton button:hover {
    background: #6544d9;
    border: 1px solid #c4b5fd;
}

.result-card {
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    margin-top: 20px;
}

.spam {
    background: #482331;
    border: 1px solid #f87171;
}

.ham {
    background: #163d39;
    border: 1px solid #34d399;
}

.footer {
    text-align: center;
    color: #9ca9c9;
    font-size: 13px;
    margin-top: 50px;
}

div[data-testid="stMetric"] {
    background: #222746;
    border: 1px solid #383e65;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #c5cbe0 !important;
}

div[data-testid="stMetricValue"] {
    color: #c4b5fd !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <div class="tag">✦ MACHINE LEARNING PROJECT</div>
    <h1>🛡️ SMS Shield</h1>
    <p>Smart SMS Spam Detection using Classical Machine Learning</p>
</div>
""", unsafe_allow_html=True)


# Model performance
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="metric-card">
        <h2>98%</h2>
        <p>Test Accuracy</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <h2>0.99</h2>
        <p>ROC-AUC Score</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
        <h2>96.71%</h2>
        <p>5-Fold CV Accuracy</p>
    </div>
    """, unsafe_allow_html=True)


st.markdown("""
<div class="input-card">
    <h2>🔍 Analyze Your Message</h2>
    <p style="color:#c5cbe0 !important;">
        Paste an SMS below. Our trained SVM model will classify it as Spam or Ham.
    </p>
</div>
""", unsafe_allow_html=True)

message = st.text_area(
    "Your SMS message",
    placeholder="Example: Congratulations! You have won a free prize. Call now...",
    height=150
)

if st.button("✦  DETECT MESSAGE", use_container_width=True):

    if message.strip() == "":
        st.warning("Please enter a message before checking.")

    else:
        clean_message = message.lower()
        clean_message = clean_message.translate(
            str.maketrans('', '', string.punctuation)
        )

        message_vector = tfidf.transform([clean_message])
        prediction = model.predict(message_vector)

        if prediction[0] == 1:
            st.markdown("""
            <div class="result-card spam">
                <h2>🚨 SPAM DETECTED</h2>
                <p>This message has been classified as spam.</p>
                <p>Be careful before clicking links or sharing personal information.</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-card ham">
                <h2>✓ HAM MESSAGE</h2>
                <p>This message has been classified as a normal message.</p>
            </div>
            """, unsafe_allow_html=True)


st.markdown("---")

with st.expander("🧠 About the Machine Learning Model"):
    st.write("""
    SMS Shield uses four classical Machine Learning algorithms:

    - Naive Bayes
    - Logistic Regression
    - K-Nearest Neighbors
    - Support Vector Machine (SVM)

    **Selected Model: SVM**

    SVM achieved the strongest overall performance in our comparison.
    The model uses TF-IDF to convert text messages into numerical features
    before classification.
    """)

st.markdown("""
<div class="footer">
    SMS SHIELD · Applied Predictive Analysis · Project 19
    <br>
    Built using Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
