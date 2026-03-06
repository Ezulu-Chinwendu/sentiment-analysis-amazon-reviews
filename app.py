import streamlit as st
import joblib
import re

# ----------------------------
# Load Model and Vectorizer
# ----------------------------
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ----------------------------
# Text Cleaning Function
# ----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text


# ----------------------------
# Streamlit Page Setup
# ----------------------------
st.set_page_config(page_title="Sentiment Analysis App")

st.title("Amazon Product Review Sentiment Analyzer")

st.write(
    "Enter a product review below and the model will predict whether the sentiment "
    "is **positive**, **neutral**, or **negative**."
)


# ----------------------------
# User Input
# ----------------------------
review = st.text_area("Enter your review here:")


# ----------------------------
# Prediction
# ----------------------------
if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review before analyzing.")
    else:

        # Clean the input
        cleaned_review = clean_text(review)

        # Convert to TF-IDF
        review_vector = vectorizer.transform([cleaned_review])

        # Predict sentiment
        prediction = model.predict(review_vector)[0]

        # Display result
        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("Positive Sentiment 😊")

        elif prediction == "negative":
            st.error("Negative Sentiment 😞")

        else:
            st.info("Neutral Sentiment 😐")