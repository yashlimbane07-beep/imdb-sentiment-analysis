import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Load the saved model and tfidf vectorizer
@st.cache_resource
def load_assets():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

try:
    model, tfidf = load_assets()
except Exception as e:
    st.error(f"Error loading models. Make sure model.joblib and tfidf.joblib are in the same folder. Details: {e}")

# Preprocessing logic matching notebook
def preprocess_text(text):
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = text.lower().strip()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# App UI
st.set_page_config(page_title="Movie Review Sentiment Analyzer", page_icon="🎬", layout="centered")
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review below to find out if it's Positive or Negative!")

review_input = st.text_area("Movie Review:", placeholder="Type your review here...")

if st.button("Analyze Sentiment", type="primary"):
    if review_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Process and predict
        clean_review = preprocess_text(review_input)
        review_vector = tfidf.transform([clean_review])

        probability = model.predict_proba(review_vector)[0]
        prediction = model.predict(review_vector)[0]

        st.subheader("Analysis Result:")
        if prediction == 1:
            st.success(f"Positive Review (Confidence: {probability[1]:.2%})")
        else:
            st.error(f"Negative Review (Confidence: {probability[0]:.2%})")

        # Optional visual aid
        st.write("**Probabilities:**")
        st.progress(probability[1], text=f"Positive: {probability[1]:.2%}")
        st.progress(probability[0], text=f"Negative: {probability[0]:.2%}")
