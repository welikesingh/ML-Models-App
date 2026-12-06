# Customer Support Ticket Classification (NLP + Streamlit)

Classifies free-text customer support tickets into **Billing**, **Technical**, **Shipping** or **Account**, and suggests which team should handle each one.

---

## 1. Business Problem

Support teams receive a large number of free-text tickets. Sorting them by hand:

- is slow, which delays the first response to the customer
- is inconsistent, because different agents send similar tickets to different teams
- costs agent time that could go into solving problems

The business needs each incoming ticket sent automatically to the right team: **Billing, Technical, Shipping or Account**.

---

## 2. Solution Provided

An NLP text classifier with a Streamlit web interface.

| Step | Component | Purpose |
|---|---|---|
| 1 | **Text preprocessing** | Lowercases the text and removes common English words (stop words) such as "the" and "is" |
| 2 | **TF-IDF vectorizer** | Turns each ticket into a vector of weighted word counts |
| 3 | **Multinomial Naive Bayes** | Predicts the most likely category |
| 4 | **Streamlit app** | Shows the category, a confidence score and which team to send the ticket to |

- **Data:** 20 labelled example tickets, 5 per category (defined in the notebook).
- **Saving:** the notebook saves the trained model as `model.pkl` and `vectorizer.pkl`.
- **Evaluation:** an 80/20 train/test split that keeps one ticket from each category in the test set. The served model is trained on all 20 tickets.

> **Limitation:** 20 tickets is far too few for production use; accuracy on the 4 test tickets is currently only 25%. Retrain on hundreds of real tickets per category before relying on it.

---

## 3. Project Structure

```
NLP-Customer-Support-Classification/
├── customer_support_classification_NLP.ipynb  # Builds the data, trains and evaluates the model, saves the .pkl files
├── cust-supp-app.py                             # Streamlit web application
├── requirements.txt                             # Python dependencies
├── README.md                                    # This file
├── model.pkl                                    # Trained Naive Bayes model (created by the notebook)
└── vectorizer.pkl                               # Fitted TF-IDF vectorizer (created by the notebook)
```

`model.pkl` and `vectorizer.pkl` are optional. The app trains its own model if they are missing.

---

## 4. How the App Works

**On startup**
- If `model.pkl` and `vectorizer.pkl` exist, the app loads them.
- Otherwise it trains the same TF-IDF + Naive Bayes model on the built-in dataset.
- The model is cached with `st.cache_resource`, so it is prepared only once.

**Sidebar**: shows where the model came from, how many words it knows, the categories and the test accuracy.

**Tab 1: 🔍 Classify a Ticket**
- Type a ticket or pick a sample, then click **Classify Ticket**.
- The app shows:
  - the predicted category with an icon
  - the team to send it to
  - the confidence score
  - a bar chart of the probability for each category
  - the words the model recognised
- If the model knows none of the words in the ticket, a warning says the prediction is a guess.

**Tab 2: 📄 Batch Classification**
- Paste one ticket per line, or upload a CSV with a `Ticket` column.
- The app shows a results table and a chart of how many tickets fall in each category.
- Download the results with **Download results as CSV**.

**Tab 3: 📊 Data & Model**
- The training data and the number of tickets per category
- The classification report (precision, recall and F1 for each category)
- How the model works step by step, and a sample of the words it knows

**Category → team**

| Category | Suggested team |
|---|---|
| 💳 Billing | Finance / Billing |
| 🛠️ Technical | Technical Support / IT |
| 📦 Shipping | Logistics / Delivery |
| 👤 Account | Account Management |

---

## 5. How to Run the Application

**Prerequisite:** Python 3.9 or later.

```powershell
# 1. Go to the project folder
cd C:\tmp\ML-Models-App\NLP-Customer-Support-Classification

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. (Optional) Run the notebook to create model.pkl and vectorizer.pkl
#    The notebook asks you to enter a ticket during the run (input() prompt).

# 5. Start the app
streamlit run cust-supp-app.py
```

The app opens in your browser at **http://localhost:8501**. Press `Ctrl + C` in the terminal to stop it.

> **Note:** save the `.pkl` files with the same scikit-learn version you run the app with (`requirements.txt` pins `1.6.1`). If the files won't load, the app shows a warning and trains a fresh model instead.

---

## 6. Manual Tests

| # | Steps | Expected Result |
|---|---|---|
| 1 | In **Classify a Ticket**, enter `I was charged twice and need a refund` and click **Classify Ticket** | 💳 **Billing**, sent to the Finance / Billing team, with a probability chart |
| 2 | In **Classify a Ticket**, enter `My parcel is delayed and tracking shows nothing` and click **Classify Ticket** | 📦 **Shipping**, sent to the Logistics / Delivery team |
| 3 | In **Classify a Ticket**, enter `hello there` and click **Classify Ticket** | A warning that none of the words are known (the prediction is a guess) |
| 4 | In **Batch Classification**, paste `Refund my payment` and `Website is down` on separate lines and click **Classify All** | A table showing **Billing** and **Technical**, a category chart and a working **Download results as CSV** button |
| 5 | In **Classify a Ticket**, leave the box empty and click **Classify Ticket** | The warning "Please enter a ticket text." |
