import html
import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Must be the first Streamlit command
st.set_page_config(
    page_title="SDG 9: SMS Spam Detector",
    page_icon="📱",
    layout="centered",
)

# --- UI Header & Problem Description ---
st.title("📱 SMS Spam Detection")
st.subheader("SDG: UN SDG 9 — Industry, Innovation and Infrastructure")
st.markdown(
    """
    **Problem Description:** Mobile telecommunications networks are one of the critical digital infrastructure 
    prone to SMS spam and phising message where is highly exposable to mobile users in terms of securit threats.
    This NLP application automatically 
    classifies SMS text messages as **Legitimate (Ham)** or **Spam** using TF-IDF feature 
    extraction and a tuned Logistic Regression classifier.
    """
)

st.info(
    "**User Instructions:** Type or paste an SMS text message into the input area below, "
    "then click **Analyze Message** to predict whether the message is legitimate or spam."
)

# --- Load Saved Vectorizer & Model ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    vectorizer = joblib.load("vectorizer.joblib")
    return model, vectorizer

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error(
        "Required model files (`model.joblib` and `vectorizer.joblib`) were not found. "
        "Please ensure both files are uploaded to the root of your GitHub repository."
    )
    st.stop()

# --- Load NLTK Tools ---
@st.cache_resource
def load_nlp_tools():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()

stop_words, lemmatizer = load_nlp_tools()

# --- Identical Preprocessing Pipeline from Training ---
def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+|\b\w+\.(?:com|co\.uk|net|org)\b", " urltoken ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[£$€]\s*\d+(?:[.,]\d+)?", " currencytoken ", text)
    text = re.sub(r"\b\d{7,}\b", " phonetoken ", text)
    text = re.sub(r"\b\d{4,6}\b", " shortcodetoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(tokens)

# --- Interactive Input & Prediction ---
# --- Interactive Input & Prediction ---
# --- Interactive Input & Prediction ---
user_input = st.text_area(
    label="Enter or paste SMS text:",
    height=150,
    placeholder="e.g., URGENT! You have won a £1,000 cash prize. Call 09061701461 now to claim!",
)

if st.button("Analyze Message", type="primary"):
    if not user_input or not user_input.strip():
        st.warning("⚠️ Please enter or paste an SMS message before submitting.")
    else:
        cleaned = clean_text(user_input)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]

        st.divider()
        st.subheader("Prediction Result")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            ham_prob = proba[0] * 100
            spam_prob = proba[1] * 100
            confidence = max(ham_prob, spam_prob)

            if prediction == 1:
                st.error(f"🚨 **Spam Message Detected** (Confidence: **{confidence:.2f}%**)")
            else:
                st.success(f"✅ **Legitimate Message (Ham)** (Confidence: **{confidence:.2f}%**)")

            st.markdown("#### Class Probabilities")
            col1, col2 = st.columns(2)
            col1.metric("Legitimate (Ham)", f"{ham_prob:.2f}%")
            col2.metric("Spam", f"{spam_prob:.2f}%")
            st.progress(float(proba[1]), text=f"Spam Probability: {spam_prob:.2f}%")
        else:
            if prediction == 1:
                st.error("🚨 **Spam Message Detected**")
            else:
                st.success("✅ **Legitimate Message (Ham)**")
