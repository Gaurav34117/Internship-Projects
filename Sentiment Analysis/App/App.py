import streamlit as st
import joblib
import re
import os

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# --------------------------------
# 2. Load Model and Vectorizer
# --------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "Models", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "Models", "tfidf_vectorizer.pkl")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model, vectorizer = load_model()

# --------------------------------
# 3. Text Preprocessing
# --------------------------------

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# --------------------------------
# 4. Application Title
# --------------------------------

st.title("🎬 IMDb Movie Review Sentiment Analyzer")

st.write(
    "Analyze movie reviews using Machine Learning "
    "and predict whether the sentiment is Positive or Negative."
)

st.divider()

# --------------------------------
# 5. User Input
# --------------------------------

st.subheader("Enter Your Movie Review")

review = st.text_area(
    "Write your review below:",
    placeholder="Example: The movie was amazing. The acting and story were excellent!",
    height=150
)

# --------------------------------
# 6. Prediction Button
# --------------------------------

if st.button("Analyze Sentiment", use_container_width=True):

    if review.strip() == "":
        st.warning("Please enter a movie review first.")

    else:
        cleaned_review = preprocess_text(review)

        transformed_review = vectorizer.transform([cleaned_review])

        prediction = model.predict(transformed_review)[0]

        # Display Prediction
        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1 or str(prediction).lower() == "positive":
            st.success("😊 Positive Sentiment")

        else:
            st.error("😞 Negative Sentiment")

        # Display Confidence if supported
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(transformed_review)[0]

            confidence = max(probabilities) * 100

            st.write(f"**Prediction Confidence: {confidence:.2f}%**")

            st.progress(float(confidence / 100))

# --------------------------------
# 7. Footer
# --------------------------------

st.divider()

st.caption(
    "Developed using Python, Streamlit, TF-IDF and Machine Learning."
)