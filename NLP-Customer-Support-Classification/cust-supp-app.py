"""
Customer Support Ticket Classification - Streamlit App
======================================================

Classifies a free-text customer support ticket into one of four
categories: Billing, Technical, Shipping, Account.

Model: TF-IDF (English stop words, lowercase) + Multinomial Naive Bayes,
mirroring customer_support_classification_NLP.ipynb.

On start-up the app loads model.pkl + vectorizer.pkl from this folder if
they exist (produced by running the notebook). Otherwise it trains the same
model on the notebook's dataset and caches it.

Run:  streamlit run cust-supp-app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"
VECTORIZER_PATH = APP_DIR / "vectorizer.pkl"

# ---------------------------------------------------------------
# Dataset (same as the notebook)
# ---------------------------------------------------------------
TRAINING_DATA = {
    "Billing": [
        "I was charged twice for my order",
        "Please refund my payment",
        "My invoice is incorrect",
        "Payment failed but money deducted",
        "Billing amount is wrong",
    ],
    "Technical": [
        "Application is crashing",
        "Website is not loading",
        "Unable to login",
        "Server error occurred",
        "Password reset is not working",
    ],
    "Shipping": [
        "My order has not arrived",
        "Package delivery is delayed",
        "Tracking number is not working",
        "Wrong product delivered",
        "Courier has not delivered my parcel",
    ],
    "Account": [
        "Please deactivate my account",
        "Unable to update profile",
        "I forgot my password",
        "Need to change email address",
        "Account has been locked",
    ],
}

CATEGORY_INFO = {
    "Billing": ("💳", "Route to the Finance / Billing team"),
    "Technical": ("🛠️", "Route to Technical Support / IT"),
    "Shipping": ("📦", "Route to Logistics / Delivery team"),
    "Account": ("👤", "Route to Account Management"),
}

SAMPLE_TICKETS = [
    "I was charged twice and need a refund",
    "The app keeps crashing when I open it",
    "My parcel is delayed and tracking shows nothing",
    "Please help me change the email on my account",
]


def build_dataframe() -> pd.DataFrame:
    rows = [
        {"Ticket": text, "Category": cat}
        for cat, texts in TRAINING_DATA.items()
        for text in texts
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing model...")
def load_or_train_model():
    """Return (model, vectorizer, source, metrics)."""
    df = build_dataframe()

    # Evaluation: 80/20 split like the notebook, but stratified so every
    # category appears in both train and test (with only 5 tickets per
    # category, a plain random split can starve a class of training data).
    X_tr_txt, X_te_txt, y_train, y_test = train_test_split(
        df["Ticket"], df["Category"], test_size=0.20, random_state=42,
        stratify=df["Category"],
    )
    eval_vec = TfidfVectorizer(stop_words="english", lowercase=True)
    X_train = eval_vec.fit_transform(X_tr_txt)
    X_test = eval_vec.transform(X_te_txt)
    eval_model = MultinomialNB().fit(X_train, y_train)
    y_pred = eval_model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
        "test_size": len(y_test),
    }

    # Prefer saved artifacts from the notebook
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECTORIZER_PATH)
            return model, vectorizer, "Loaded model.pkl / vectorizer.pkl", metrics
        except Exception as exc:  # incompatible pickle, etc.
            st.warning(f"Could not load saved model ({exc}). Retraining instead.")

    # Otherwise train the same pipeline on the FULL dataset for serving
    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    model = MultinomialNB().fit(vectorizer.fit_transform(df["Ticket"]), df["Category"])
    return model, vectorizer, "Trained in-app on full dataset (no .pkl found)", metrics


def classify(texts, model, vectorizer) -> pd.DataFrame:
    vec = vectorizer.transform(texts)
    preds = model.predict(vec)
    probs = model.predict_proba(vec)
    known_words = vec.getnnz(axis=1)
    return pd.DataFrame(
        {
            "Ticket": texts,
            "Predicted Category": preds,
            "Confidence": probs.max(axis=1),
            "Known words": known_words,
        }
    ), probs


# ---------------------------------------------------------------
# UI
# ---------------------------------------------------------------
st.set_page_config(
    page_title="Customer Support Ticket Classifier", page_icon="🎫", layout="wide"
)

model, vectorizer, model_source, metrics = load_or_train_model()
classes = list(model.classes_)

with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "Automatically routes customer support tickets to the right team "
        "using NLP (TF-IDF) and a Multinomial Naive Bayes classifier."
    )
    st.markdown(f"**Model source:** {model_source}")
    st.markdown(f"**Vocabulary size:** {len(vectorizer.vocabulary_)}")
    st.markdown(f"**Categories:** {', '.join(classes)}")
    st.metric("Hold-out accuracy", f"{metrics['accuracy']:.0%}")
    st.caption(
        f"Evaluated on {metrics['test_size']} held-out tickets; "
        "the dataset is small, so treat this as indicative only."
    )

st.title("🎫 Customer Support Ticket Classifier")
st.write("Enter a customer ticket and the model will predict which team should handle it.")

tab_single, tab_batch, tab_model = st.tabs(
    ["🔍 Classify a Ticket", "📄 Batch Classification", "📊 Data & Model"]
)

# ---- Single ticket ---------------------------------------------
with tab_single:
    sample = st.selectbox(
        "Pick a sample ticket (optional)", ["-- type your own --"] + SAMPLE_TICKETS
    )
    default_text = "" if sample.startswith("--") else sample
    ticket = st.text_area(
        "Customer ticket",
        value=default_text,
        height=120,
        placeholder="e.g. My payment failed but the money was deducted",
    )

    if st.button("Classify Ticket", type="primary"):
        if not ticket.strip():
            st.warning("Please enter a ticket text.")
        else:
            result, probs = classify([ticket.strip()], model, vectorizer)
            row = result.iloc[0]
            category = row["Predicted Category"]
            icon, action = CATEGORY_INFO.get(category, ("🏷️", ""))

            if row["Known words"] == 0:
                st.warning(
                    "None of the words in this ticket appear in the model's "
                    "vocabulary, so the prediction is essentially a guess. "
                    "Try describing the issue with more specific words."
                )

            c1, c2 = st.columns(2)
            c1.success(f"### {icon} {category}")
            c1.write(f"**Suggested action:** {action}")
            c2.metric("Confidence", f"{row['Confidence']:.1%}")

            prob_df = (
                pd.DataFrame({"Category": classes, "Probability": probs[0]})
                .sort_values("Probability", ascending=False)
                .set_index("Category")
            )
            st.subheader("Probability by category")
            st.bar_chart(prob_df)

            matched = [
                w for w in vectorizer.build_analyzer()(ticket) if w in vectorizer.vocabulary_
            ]
            st.caption(
                "Keywords recognised by the model: "
                + (", ".join(sorted(set(matched))) if matched else "none")
            )

# ---- Batch -------------------------------------------------------
with tab_batch:
    st.write(
        "Paste one ticket per line, **or** upload a CSV that has a `Ticket` column."
    )
    pasted = st.text_area("Tickets (one per line)", height=150, key="batch_text")
    uploaded = st.file_uploader("…or upload CSV", type=["csv"])

    if st.button("Classify All"):
        texts = []
        if uploaded is not None:
            try:
                up_df = pd.read_csv(uploaded)
                if "Ticket" not in up_df.columns:
                    st.error("The CSV must contain a column named 'Ticket'.")
                else:
                    texts = up_df["Ticket"].dropna().astype(str).tolist()
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
        else:
            texts = [t.strip() for t in pasted.splitlines() if t.strip()]

        if texts:
            result, _ = classify(texts, model, vectorizer)
            show = result.copy()
            show["Confidence"] = show["Confidence"].map("{:.1%}".format)
            st.dataframe(show, width="stretch")
            st.bar_chart(result["Predicted Category"].value_counts())
            st.download_button(
                "⬇️ Download results as CSV",
                result.to_csv(index=False).encode("utf-8"),
                file_name="classified_tickets.csv",
                mime="text/csv",
            )
        elif uploaded is None:
            st.warning("Please paste at least one ticket or upload a CSV.")

# ---- Data & model ------------------------------------------------
with tab_model:
    df = build_dataframe()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Training dataset")
        st.dataframe(df, width="stretch", height=400)
    with c2:
        st.subheader("Tickets per category")
        st.bar_chart(df["Category"].value_counts())

    st.subheader("Classification report (hold-out set)")
    report_df = pd.DataFrame(metrics["report"]).T
    st.dataframe(report_df.style.format("{:.2f}"), width="stretch")

    st.subheader("Pipeline")
    st.markdown(
        """
1. **Input text** → lowercased, English stop words removed
2. **TF-IDF vectorizer** → converts text into a weighted word-frequency vector
3. **Multinomial Naive Bayes** → predicts the most probable category
4. **Output** → category, confidence and suggested routing team
"""
    )
    st.caption("Sample features: " + ", ".join(vectorizer.get_feature_names_out()[:30]))
