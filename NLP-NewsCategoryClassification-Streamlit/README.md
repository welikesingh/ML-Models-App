# 📰 News Category Classification (NLP + Streamlit)

A web app that reads a news headline and predicts its category: **Sports, Politics, Technology, Business or Entertainment**.
It uses a TF-IDF text vectorizer and a Multinomial Naive Bayes classifier (scikit-learn), served through Streamlit.

---

## 1. Business Problem

News publishers, aggregators and media-monitoring teams receive thousands of headlines a day. Tagging each one by hand is:

- **Slow**: editors spend time on routine tagging instead of content.
- **Inconsistent**: different people tag the same story differently.
- **Hard to scale**: volume spikes (elections, tournaments, market events) overwhelm manual teams.

An automated classifier tags each headline the moment it arrives, so content can be routed, filtered and personalised without manual effort.

### Problems this solves

| Use case | How the classifier helps |
|---|---|
| **News portals / apps** | Auto-place articles in the right section (Sports, Business, …) on publish |
| **News aggregators** | Sort feeds from many sources into one consistent set of categories |
| **Personalised feeds & newsletters** | Show readers only the categories they follow |
| **Media monitoring / PR** | Track how much coverage a brand or topic gets per category |
| **Ad targeting** | Place ads next to relevant content (e.g. finance ads on Business news) |
| **Content moderation & routing** | Send each story to the right editorial desk automatically |
| **Analytics** | Report trends, e.g. "Technology coverage grew 20% this month" |

---

## 2. Business Requirements

### Functional requirements

| ID | Requirement |
|---|---|
| FR-1 | The user can enter a free-text news headline in a web interface. |
| FR-2 | The system predicts one of 5 categories: Sports, Politics, Technology, Business, Entertainment. |
| FR-3 | The system shows how likely each category is (confidence per category). |
| FR-4 | The system warns the user when none of the headline's words are known to the model. |
| FR-5 | The system rejects empty input with a clear message. |
| FR-6 | The user can view the training dataset and the words the model learned. |
| FR-7 | The user can see model quality (accuracy, precision, recall, F1). |
| FR-8 | The user can retrain the model from the app. |
| FR-9 | The trained model and vectorizer are saved (`pmodel.pkl`, `pvectorizer.pkl`) for reuse. |

### Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | A prediction returns in under 1 second. |
| NFR-2 | Runs on a standard laptop; no GPU needed. |
| NFR-3 | Works in any modern web browser. |
| NFR-4 | Model training is reproducible (fixed `random_state=42`). |

---

## 3. Project Structure

```
NLP-NewsCategoryClassification-Streamlit/
├── News_Category_Classification_using_NLP.ipynb   # Original notebook (model development)
├── news-classification-app.py                      # Streamlit web app
├── pmodel.pkl                                     # Saved Naive Bayes model (created on first run)
├── pvectorizer.pkl                                # Saved TF-IDF vectorizer (created on first run)
├── requirements.txt                               # Python dependencies
└── README.md
```

## 4. How It Works

1. **Dataset**: 20 labelled headlines, 4 per category.
2. **Text to numbers**: `TfidfVectorizer(stop_words="english", lowercase=True)` turns each headline into word-importance scores and ignores common words like "the" and "is".
3. **Split**: 80% for training, 20% for testing (`random_state=42`).
4. **Model**: `MultinomialNB` learns which words point to which category.
5. **Predict**: a new headline is vectorized the same way, and the model returns the most likely category.

---

## 5. How to Run the Application

### Prerequisites
- Python 3.9 or newer

### Dependencies (`requirements.txt`)

| Package | Version | Used for |
|---|---|---|
| streamlit | >= 1.49 | Web interface (1.49+ needed for `width="stretch"` on tables) |
| scikit-learn | == 1.6.1 | TF-IDF vectorizer, Naive Bayes model, metrics |
| pandas | >= 1.5 | Dataset and result tables |
| joblib | >= 1.3 | Saving and loading the model (`.pkl` files) |
| numpy | >= 1.23 | Numerical arrays (used by scikit-learn and pandas) |

scikit-learn is pinned to one exact version because `.pkl` files saved by one scikit-learn version may not load correctly in another.

### Steps

```bash
# 1. Go to the project folder
cd NLP-NewsCategoryClassification-Streamlit

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the app
streamlit run news-classification-app.py
```

The app opens at **http://localhost:8501**.

### Using the app
- **Predict tab**: type a headline and click **Classify**.
- **Dataset tab**: view the training headlines and the words the model learned.
- **Evaluation tab**: view the classification report.
- **Sidebar**: accuracy, vocabulary size, and the **Retrain model** button.

---

## 6. Example Tests

### Manual test cases (Predict tab)

These are the actual outputs of the current model.

| # | Input headline | Expected | Actual | Result |
|---|---|---|---|---|
| 1 | Stock market crashed after the budget | Business | Business | ✅ Pass |
| 2 | New AI chip launched by Google | Technology | Technology | ✅ Pass |
| 3 | Prime Minister announced election dates | Politics | Politics | ✅ Pass |
| 4 | The movie won an award at the box office | Entertainment | Entertainment | ✅ Pass |
| 5 | Music concert tickets sold out | Entertainment | Entertainment | ✅ Pass |
| 6 | Startup raised funding for AI model | Business / Technology | Technology | ⚠️ Mixed topic |
| 7 | Cricket team won the world cup final | Sports | Politics | ❌ Fail (see limitations) |
| 8 | Weather is pleasant today | None of the 5 | Politics (low confidence) | ⚠️ Out of scope |

### Input validation tests

| # | Action | Expected behaviour |
|---|---|---|
| 9 | Click **Classify** with an empty box | Warning: "Please enter a headline." |
| 10 | Enter `xyz qwerty` (no known words) | Info message that the prediction is just a guess |
| 11 | Click **Retrain model** in the sidebar | Model retrains; the same accuracy is shown (training is reproducible) |
 
---

## 7. Known Limitations

This project is a **proof of concept**. It shows the approach but is not ready for production use.

- **Very small dataset**: only 20 headlines. Any word the model hasn't seen is ignored.
- **Uneven training split**: with this random split, only 2 Sports headlines end up in training, so Sports headlines are often predicted wrongly (test 7 above).
- **Low confidence**: predictions usually come with only 25–45% confidence.
- **Noisy accuracy**: the test set is only 4 headlines.
- **Fixed categories**: any headline outside the 5 categories (e.g. weather, health) is forced into one of them.
- **Data leakage**: the vectorizer is fitted on all the data before the train/test split, so the reported accuracy is slightly optimistic.

## 8. Next Steps for Production

1. Train on a real labelled dataset (thousands of headlines per category, e.g. a public news-category dataset).
2. Use a stratified split (`stratify=y`) and cross-validation for reliable metrics.
3. Fit the vectorizer on training data only (use an sklearn `Pipeline`).
4. Add an "Other / Unknown" category, or a confidence threshold below which the headline goes to manual review.
5. Compare stronger models (Logistic Regression, Linear SVM, or transformer models such as BERT).
6. Expose the model as a REST API for integration with CMS and feed systems.
