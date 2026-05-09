import streamlit as st
import pandas as pd
import nltk
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Text preprocessing


def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return ' '.join(words)

# CACHE MODEL


@st.cache_resource
def load_model():

    # Load dataset
    df = pd.read_csv('dataset/bbc-text.csv')

    # Clean text
    df['cleaned_text'] = df['text'].apply(preprocess)

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=5000)

    X = tfidf.fit_transform(df['cleaned_text'])
    y = df['category']

    # Train model
    model = MultinomialNB()
    model.fit(X, y)

    return model, tfidf


# Load once only
model, tfidf = load_model()

# UI

st.set_page_config(
    page_title="News Classifier",
    page_icon="📰",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: white;
    }

    .title {
        font-size: 50px;
        font-weight: bold;
        text-align: center;
        color: #38bdf8;
    }

    .subtitle {
        text-align: center;
        font-size: 20px;
        color: #cbd5e1;
        margin-bottom: 30px;
    }

    .prediction-box {
        padding: 20px;
        border-radius: 15px;
        background: linear-gradient(to right, #2563eb, #7c3aed);
        color: white;
        font-size: 28px;
        text-align: center;
        font-weight: bold;
        margin-top: 20px;
    }

    textarea {
        font-size: 18px !important;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="title">📰 News Article Classifier</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">AI-powered NLP model that predicts the category of news articles</div>',
    unsafe_allow_html=True
)

# Text Area
user_article = st.text_area(
    "✍ Enter News Article",
    height=250,
    placeholder="Paste your news article here..."
)

# Button
if st.button("🚀 Predict Category"):

    clean_article = preprocess(user_article)

    vector_article = tfidf.transform([clean_article])

    prediction = model.predict(vector_article)

    st.markdown(
        f'<div class="prediction-box">Predicted Category: {prediction[0].upper()}</div>',
        unsafe_allow_html=True
    )

# Sidebar
st.sidebar.title("📌 About Project")

st.sidebar.info("""
This project uses:

- NLP
- TF-IDF Vectorization
- Naive Bayes Algorithm
- Streamlit Web App

Built using Python ❤️
""")
