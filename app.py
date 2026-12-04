import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources quietly for Streamlit Cloud
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Page configuration
st.set_page_config(
    page_title="SDG 16: Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Load saved model and TF-IDF vectorizer
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.joblib")
    vectorizer = joblib.load("vectorizer.joblib")
    return model, vectorizer

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files (`model.joblib` or `vectorizer.joblib`) were not found. "
        "Ensure both files are in the same directory as `app.py`."
    )
    st.stop()

# Text preprocessing (must match your training notebook)
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)   # Remove URLs
    text = re.sub(r"<.*?>", "", text)                     # Remove HTML tags
    text = re.sub(r"[^a-z\s]", "", text)                  # Keep letters & spaces only
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# --- UI Layout (Section 5 Requirements) ---
st.title("📰 Fake News Detection System")
st.subheader("Aligned with UN SDG 16: Peace, Justice and Strong Institutions")

st.markdown(
    """
    **Problem Description:** Online misinformation and fabricated news articles undermine 
    public trust, distort democratic processes, and threaten institutional integrity. This NLP 
    application classifies news headlines and articles as **Real News** or **Fake News** using 
    TF-IDF feature extraction and a trained machine learning classifier.
    """
)

st.info(
    "**Instructions:** Paste a news headline, article excerpt, or full news text into the box below, "
    "then click **Analyze News** to check whether it is classified as Real or Fake."
)

user_input = st.text_area(
    label="Enter or paste news text here:",
    height=200,
    placeholder="Paste a news headline or article body here..."
)

if st.button("Analyze News", type="primary"):
    # Basic handling for empty or whitespace-only input
    if not user_input or not user_input.strip():
        st.warning("⚠️ Please enter or paste some news text before clicking Analyze News.")
    else:
        cleaned = clean_text(user_input)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]

        # Optional confidence score if the chosen classifier supports predict_proba
        confidence_text = ""
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = max(proba) * 100
            confidence_text = f" (Confidence: **{confidence:.2f}%**)"

        st.divider()
        st.subheader("Prediction Result")

        # WELFake target mapping: 1 = Real News, 0 = Fake News
        if prediction == 1:
            st.success(f"✅ **Real News**{confidence_text}")
        else:
            st.error(f"🚨 **Fake News**{confidence_text}")