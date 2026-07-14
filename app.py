"""
Movie Genre Classification - Streamlit Application

Predicts a movie's genre from its plot summary using a pre-trained
Linear SVM classifier and a TF-IDF vectorizer.
"""

import re
import string

import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

MODEL_PATH = "models/genre_classifier.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"


def download_nltk_resources() -> None:
    """Download required NLTK resources if not already present."""
    resources = {
        "stopwords": "corpora/stopwords",
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
    }
    for name, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name)


@st.cache_resource
def load_nlp_objects():
    """Load stopwords and lemmatizer used during training."""
    download_nltk_resources()
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


@st.cache_resource
def load_artifacts():
    """Load the trained model and TF-IDF vectorizer from disk."""
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def preprocess_text(text: str, stop_words: set, lemmatizer: WordNetLemmatizer) -> str:
    """
    Clean and normalize raw plot text.

    This mirrors the exact preprocessing function used during model
    training and must not be modified.
    """
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    tokens = nltk.word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)


def predict_genre(plot: str, model, vectorizer, stop_words, lemmatizer) -> str:
    """Predict the genre for a given plot summary."""
    cleaned_plot = preprocess_text(plot, stop_words, lemmatizer)
    vectorized_plot = vectorizer.transform([cleaned_plot])
    prediction = model.predict(vectorized_plot)
    return prediction[0]


def main() -> None:
    st.set_page_config(
        page_title="Movie Genre Classifier",
        page_icon="🎬",
        layout="centered",
    )

    st.title("🎬 Movie Genre Classification")
    st.write(
        "Enter a movie plot summary below, and the model will predict "
        "the most likely genre using a TF-IDF + Linear SVM pipeline."
    )

    try:
        stop_words, lemmatizer = load_nlp_objects()
        model, vectorizer = load_artifacts()
    except FileNotFoundError as exc:
        st.error(
            "Required model files were not found. Please ensure "
            f"'{MODEL_PATH}' and '{VECTORIZER_PATH}' exist.\n\n"
            f"Details: {exc}"
        )
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"An unexpected error occurred while loading resources: {exc}")
        return

    plot_text = st.text_area(
        "Movie Plot Summary",
        height=200,
        placeholder="e.g. A young detective investigates a series of "
        "mysterious murders while uncovering a dangerous criminal "
        "conspiracy.",
    )

    if st.button("Predict Genre", type="primary"):
        if not plot_text or not plot_text.strip():
            st.warning("Please enter a movie plot summary before predicting.")
        else:
            try:
                genre = predict_genre(
                    plot_text, model, vectorizer, stop_words, lemmatizer
                )
                st.success(f"Predicted Genre: **{genre.title()}**")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
