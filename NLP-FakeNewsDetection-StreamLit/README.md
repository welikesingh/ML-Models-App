# 📰 Fake News Detector (NLP + Streamlit)

A small web app that reads a news headline or short article and predicts whether it looks **Real** or **Fake**, along with a confidence score.

---

## 1. Purpose of the App

Misinformation spreads quickly on social media, messaging apps and news aggregators. Checking every story by hand is slow and expensive. This app shows how Natural Language Processing (NLP) and Machine Learning can **screen news text automatically** and flag suspicious content before it spreads further.

What the app does:

- Accepts free-text news input (a headline or short paragraph).
- Converts the text into numeric features using **TF-IDF** (Term Frequency–Inverse Document Frequency).
- Classifies it with a **Multinomial Naive Bayes** model.
- Displays the predicted label (Real / Fake), the confidence %, and the probability for each class.
- Warns the user when none of the input words are known to the model, so the prediction is not trusted blindly.

> ⚠️ **Note:** The current model was trained on a small demo dataset of 10 headlines (50-word vocabulary). It shows the end-to-end workflow and is **not** a production fact-checker.

---

## 2. Business Requirement

| # | Requirement | How the app meets it |
|---|-------------|----------------------|
| BR-1 | Quickly flag possibly fake news to cut the manual review workload for content moderators and editors. | Gives an instant prediction for any pasted text. |
| BR-2 | Give a measure of certainty so reviewers can decide what to look at first. | Shows the confidence % and per-class probability bars. |
| BR-3 | Be usable by non-technical staff without writing code. | Simple browser UI built with Streamlit: paste text and click one button. |
| BR-4 | Be lightweight and cheap to run. | Uses classic ML (TF-IDF + Naive Bayes): no GPU needed, model files are a few KB. |
| BR-5 | Be transparent about its limits. | Sidebar shows the model type and vocabulary size, and the app warns when the input contains unknown words. |

**Target users:** news portals, social media moderation teams, fact-checking organisations, and media-literacy / educational platforms.

**Possible business value:**

- Lower moderation cost through automatic first-level screening.
- Faster response to viral misinformation.
- Better trust in the platform and its brand.

---

## 3. Project Structure

```
NLP-FakeNewsDetection-StreamLit/
├── fake-news-app.py                       # Streamlit web application
├── Fake_News_Detection_using_NLP.ipynb    # Notebook: dataset, training, evaluation, saving model
├── model.pkl                              # Trained Multinomial Naive Bayes classifier
├── vectorizer.pkl                         # Fitted TF-IDF vectorizer
├── requirements.txt                       # Python dependencies
└── README.md
```

---

## 4. Steps to Run the Application

### Prerequisites
- Python 3.9 or later (developed on Python 3.12)
- `pip`

### Step 1: Open the project folder
```bash
cd C:\tmp\ML-Models-App\NLP-FakeNewsDetection-StreamLit
```

### Step 2: (Recommended) Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```
> `scikit-learn` is pinned to `1.6.1` so it matches the version used to create `model.pkl` and `vectorizer.pkl`.

### Step 4: Run the Streamlit app
```bash
streamlit run fake-news-app.py
```

### Step 5: Open the app in your browser
Streamlit opens it automatically. If it does not, go to **http://localhost:8501**.

To stop the app, press `Ctrl + C` in the terminal.

### (Optional) Retrain the model
Open `Fake_News_Detection_using_NLP.ipynb` in Jupyter or VS Code and run all cells. This rebuilds and overwrites `model.pkl` and `vectorizer.pkl`. Add more labelled rows to the dataset in the notebook to improve accuracy.

---

## 5. How to Use the App

1. Paste or type a news headline or short article into the **News text** box.
2. Click **Check news**.
3. Read the result:
   - ✅ **Green box**: the model thinks the news is **REAL**.
   - 🚨 **Red box**: the model thinks the news is **FAKE**.
   - The **confidence %** shows how sure the model is.
4. Look at the **Class probabilities** section to see the score for each class (Real / Fake).
5. If you see a blue info message saying none of the words are in the vocabulary, the prediction is only a guess based on class balance. Try different wording.
6. The **sidebar** shows the model details and vocabulary size.

---

## 6. Test Case Example

**Test Case ID:** TC-01: Detect a fabricated news headline

| Field | Details |
|-------|---------|
| **Precondition** | App is running at `http://localhost:8501` and `model.pkl` and `vectorizer.pkl` are in the project folder. |
| **Input** | `Drinking hot water cures every disease and aliens confirm it` |
| **Steps** | 1. Paste the input into the **News text** box.<br>2. Click **Check news**. |
| **Expected Result** | A red box reading: 🚨 *This looks like **FAKE** news (71.5% confidence)* |
| **Class probabilities** | Fake: **71.5%**, Real: **28.5%** |
| **Status** | ✅ Pass |

**More quick checks:**

| Input | Expected Prediction | Confidence |
|-------|---------------------|------------|
| `Government launches new healthcare scheme for poor families` | Real | 68.2% |
| `Aliens landed in New York yesterday` | Fake | 67.7% |
| *(empty input)* | Warning: "Please enter some text first." | n/a |

---

## 7. Tech Stack

- **Python**: core language
- **scikit-learn**: TF-IDF vectorizer and Multinomial Naive Bayes
- **joblib**: saving and loading the model
- **Streamlit**: web user interface
- **pandas / Jupyter**: data preparation and training notebook

---

## 8. Limitations & Future Improvements

- Trained on only 10 sample headlines, so accuracy on real-world news is limited.
- Words outside the 50-word vocabulary are ignored.
- **Next steps:** train on a large public dataset (for example, the Kaggle Fake and Real News dataset), try Logistic Regression or transformer models (BERT), add model evaluation metrics to the UI, and deploy to Streamlit Community Cloud.
