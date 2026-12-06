"""
News Category Classification - Streamlit App
Based on News_Category_Classification_using_NLP.ipynb
(TF-IDF vectorizer + Multinomial Naive Bayes)

Run with:  streamlit run news-classification-app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "pmodel.pkl"
VECTORIZER_PATH = BASE_DIR / "pvectorizer.pkl"

# ---------------------------------------------------------------
# Dataset (same as the notebook)
# ---------------------------------------------------------------
DATA = {
    "News": [
        # Sports
        "India won the cricket world cup",
        "Virat Kohli scored a century",
        "Football team won the championship",
        "Olympics will begin next month",
        # Politics
        "Government introduced a new tax policy",
        "Prime Minister addressed the nation",
        "Parliament passed the education bill",
        "Election results announced today",
        # Technology
        "Artificial Intelligence is transforming industries",
        "Google launches new AI model",
        "Python is popular for data science",
        "Cyber security threats are increasing",
        # Business
        "Stock market reached a record high",
        "Company reported huge quarterly profit",
        "Gold prices increased today",
        "New startup raised funding",
        # Entertainment
        "The new movie broke box office records",
        "Actor won the best performance award",
        "Music concert attracted thousands",
        "New web series released today",
    ],
    "Category": (
        ["Sports"] * 4
        + ["Politics"] * 4
        + ["Technology"] * 4
        + ["Business"] * 4
        + ["Entertainment"] * 4
    ),
}

CATEGORY_ICONS = {
    "Sports": "🏏",
    "Politics": "🏛️",
    "Technology": "💻",
    "Business": "📈",
    "Entertainment": "🎬",
}


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.DataFrame(DATA)


@st.cache_resource
def train_model():
    """Train exactly as the notebook does and return artifacts + metrics."""
    df = load_dataset()
    X, y = df["News"], df["Category"]

    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    X_vector = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vector, y, test_size=0.20, random_state=42
    )

    model = MultinomialNB()
    model.fit(X_train, y_train)

    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)
    report = classification_report(
        y_test, prediction, output_dict=True, zero_division=0
    )

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    return model, vectorizer, accuracy, report


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.set_page_config(page_title="News Category Classifier", page_icon="📰")
st.title("📰 News Category Classification")
st.caption("TF-IDF + Multinomial Naive Bayes")

# Always train once per session so metrics are available; this also
# (re)writes pmodel.pkl / pvectorizer.pkl like the notebook's Step 12.
model, vectorizer, accuracy, report = train_model()

with st.sidebar:
    st.header("Model Info")
    st.metric("Test Accuracy", f"{accuracy:.2%}")
    st.metric("Vocabulary Size", len(vectorizer.vocabulary_))
    st.write("**Categories:**", ", ".join(model.classes_))
    if st.button("🔁 Retrain model"):
        train_model.clear()
        st.rerun()

tab_predict, tab_data, tab_eval = st.tabs(["Predict", "Dataset", "Evaluation"])

with tab_predict:
    headline = st.text_input(
        "Enter a news headline",
        placeholder="e.g. Stock market crashed after the budget",
    )
    if st.button("Classify", type="primary"):
        if not headline.strip():
            st.warning("Please enter a headline.")
        else:
            news_vector = vectorizer.transform([headline])
            if news_vector.nnz == 0:
                st.info(
                    "None of the words in this headline are in the model's "
                    "vocabulary, so the prediction is just a guess."
                )
            result = model.predict(news_vector)[0]
            st.success(
                f"Predicted Category: {CATEGORY_ICONS.get(result, '')} **{result}**"
            )

            proba = model.predict_proba(news_vector)[0]
            proba_df = (
                pd.DataFrame({"Category": model.classes_, "Probability": proba})
                .sort_values("Probability", ascending=False)
                .set_index("Category")
            )
            st.subheader("Class probabilities")
            st.bar_chart(proba_df)

with tab_data:
    df = load_dataset()
    st.write(f"{len(df)} headlines across {df['Category'].nunique()} categories")
    st.dataframe(df, width="stretch")
    st.subheader("Sample features")
    st.write(", ".join(vectorizer.get_feature_names_out()[:30]))

with tab_eval:
    st.write(
        "Test set is 20% of the data (4 headlines), so accuracy is very noisy."
    )
    st.subheader("Classification Report")
    st.dataframe(pd.DataFrame(report).transpose().round(2), width="stretch")
