# Student Performance Prediction (Linear Regression + Streamlit + MongoDB)

A Streamlit web app that predicts a student's **Performance Index** from their study habits, using a scikit-learn Linear Regression model. Every request and its predicted score are saved to MongoDB Atlas, so they can be analysed later and used to improve the model.

---

## 1. Business Problem

Schools, coaching institutes and students themselves often find out that a student is under-performing only after exam results come out, which is too late to act. They need an early, simple way to answer:

> *"Given how a student studies, sleeps and prepares, what score are they likely to get?"*

A quick, data-driven estimate helps to:
- identify at-risk students early and plan an intervention,
- show students which habits (study hours, practice papers, sleep) affect their outcome,
- collect real-world input data over time to evaluate and retrain the model.

## 2. Solution Provided

- **Model:** A Linear Regression model trained on 10,000 student records ([Student_Performance.csv](Student_Performance.csv)) to predict `Performance Index` (roughly 10–100).
  - Features: `Hours Studied`, `Previous Scores`, `Extracurricular Activities` (Yes/No), `Sleep Hours`, `Sample Question Papers Practiced`.
  - Preprocessing: `LabelEncoder` for the Yes/No column and `StandardScaler` for all features.
  - Test-set results (80/20 split, from the notebook): **R² ≈ 0.986**, **MSE ≈ 5.23**.
  - The model, scaler and encoder are saved together as a tuple in [student_lr_final_model.pkl](student_lr_final_model.pkl).
- **Web app:** A Streamlit form ([student-model-callApp.py](student-model-callApp.py)) collects the five inputs, preprocesses them the same way as in training, and shows the predicted score.
- **Persistence:** Each request is stored with its prediction as a document in MongoDB Atlas (database `student`, collection `student_pred`). These records can be used for monitoring and future retraining.

```
User ──▶ Streamlit form ──▶ LabelEncoder + StandardScaler ──▶ LinearRegression ──▶ Predicted score
                                                                        │
                                                                        ▼
                                                     MongoDB Atlas (student.student_pred)
```

## 3. Project Structure

```
FSD-Linear-Regression-Mongo-StreamLit/
├── 9th_feb_Linear-Regression-Model.ipynb   # EDA, preprocessing, training, evaluation, model export
├── Student_Performance.csv                 # Dataset: 10,000 rows, 5 features + target
├── student_lr_final_model.pkl              # Pickled (model, scaler, label_encoder) tuple
├── student-model-callApp.py                # Streamlit app: input form, prediction, MongoDB insert
├── mongodb_connect.py                      # Utility script to test (ping) the MongoDB connection
├── ---mongodb_connect.py                   # Older copy of the connection test (another cluster), not used
├── requirements.txt                        # Python dependencies
└── README.md                               # This file
```

## 4. Tech Stack

| Layer            | Technology                                      |
|------------------|-------------------------------------------------|
| Language         | Python 3.12                                     |
| ML / Data        | scikit-learn (LinearRegression, StandardScaler, LabelEncoder), pandas, NumPy |
| Model storage    | pickle                                          |
| Web UI           | Streamlit                                       |
| Database         | MongoDB Atlas, accessed with PyMongo (Server API v1) |
| Experimentation  | Jupyter Notebook                                |

Tested locally with: Streamlit 1.54.0, scikit-learn 1.9.0, PyMongo 4.19.0.

## 5. How to Run the Application

### Prerequisites
- Python 3.10 or later
- A MongoDB Atlas cluster (the free tier is enough) with a database user, and your IP address on the Atlas network access list

### Steps

```bash
# 1. Go to the project folder
cd FSD-Linear-Regression-Mongo-StreamLit

# 2. (Recommended) create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
#    (requirements.txt lists only scikit-learn and pymongo, so install the rest as well)
pip install -r requirements.txt
pip install streamlit pandas numpy

# 4. Set your MongoDB connection string
#    Edit the `uri` variable in student-model-callApp.py (and in mongodb_connect.py)
#    to point to your own cluster: mongodb+srv://<user>:<password>@<cluster-host>/?appName=Cluster0

# 5. (Optional) check that MongoDB is reachable
python mongodb_connect.py
#    Expected: "Pinged your deployment. You successfully connected to MongoDB!"

# 6. Start the app
streamlit run student-model-callApp.py
```

Open **http://localhost:8501** in your browser.

> Use the same scikit-learn version to load the `.pkl` file that was used to create it. If you see version warnings or errors when the model loads, rerun the notebook to create a new pickle.

### Retraining the model (optional)
Open `9th_feb_Linear-Regression-Model.ipynb` in Jupyter or VS Code and run all cells. This creates a new `student_lr_final_model.pkl`.

## 6. How to Use the App

1. Open the app at `http://localhost:8501`.
2. Fill in the form:

   | Field                              | Allowed range | Default |
   |------------------------------------|---------------|---------|
   | Hours studied                      | 1 – 10        | 5       |
   | Previous score                     | 40 – 100      | 70      |
   | Extra curricular activity          | Yes / No      | Yes     |
   | Sleeping hours                     | 4 – 10        | 7       |
   | Number of question papers solved   | 0 – 10        | 5       |

3. Click **predict-your_score**.
4. The predicted Performance Index appears in a green success box, for example `your prediciotn result is [90.90107694]`.
5. The same inputs, with the prediction rounded to 2 decimals, are saved in MongoDB `student.student_pred`, for example:
   ```json
   {
     "Hours Studied": 7,
     "Previous Scores": 99,
     "Extracurricular Activities": 1,
     "Sleep Hours": 9,
     "Sample Question Papers Practiced": 1,
     "prediction": 90.9
   }
   ```
   `Extracurricular Activities` is stored as its encoded value (`1` = Yes, `0` = No).

## 7. Manual Tests

The expected values below were produced by running the saved model directly. Allow small differences if the model is retrained.

### Test 1: Known record from the dataset (high performer)
| Step | Action | Expected Result |
|------|--------|-----------------|
| 1 | Enter Hours = 7, Previous = 99, Extra = Yes, Sleep = 9, Papers = 1 | Inputs accepted |
| 2 | Click **predict-your_score** | Prediction ≈ **90.90** (actual value in the dataset: 91.0) |
| 3 | Open MongoDB Atlas → `student` → `student_pred` | A new document with `prediction: 90.9` and `Extracurricular Activities: 1` |

### Test 2: Known record from the dataset (average performer, "No" activity)
| Step | Action | Expected Result |
|------|--------|-----------------|
| 1 | Enter Hours = 4, Previous = 82, Extra = No, Sleep = 4, Papers = 2 | Inputs accepted |
| 2 | Click **predict-your_score** | Prediction ≈ **62.31** (actual value in the dataset: 65.0) |
| 3 | Check MongoDB | A new document with `prediction: 62.31` and `Extracurricular Activities: 0` |

### Test 3: Boundary values and input validation
| Step | Action | Expected Result |
|------|--------|-----------------|
| 1 | Enter all minimums: Hours = 1, Previous = 40, Extra = No, Sleep = 4, Papers = 0 | Prediction ≈ **10.48** (lowest end) |
| 2 | Enter all maximums: Hours = 10, Previous = 100, Extra = Yes, Sleep = 10, Papers = 10 | Prediction ≈ **102.51**. This is above 100 and shows that linear regression does not limit its output (see Limitations) |
| 3 | Try to type Hours = 15 or Previous = 30 | Streamlit does not accept values outside the allowed range |
| 4 | Stop the internet connection or use a wrong Mongo URI, then click predict | The prediction is still shown, but the MongoDB insert fails with an error/timeout in the app |

## 8. Limitations

- **Hard-coded credentials:** The MongoDB connection string (with username and password) is written directly in `student-model-callApp.py` and `mongodb_connect.py`. Anyone who can read the code can access the database. **Rotate the password** and move the URI to an environment variable or `.streamlit/secrets.toml`.
- **Incomplete `requirements.txt`:** It leaves out `streamlit`, `pandas` and `numpy`, and does not pin versions. A pickle can break across scikit-learn versions.
- **Data leakage / scaler issue in training:** In the notebook, the scaler is fitted again on the test set (`scaler.fit_transform(x_test)`), so the saved scaler is fitted on test data, not training data. The reported metrics are a little unreliable.
- **Unbounded output:** Linear regression can predict values outside the real 10–100 range (for example, 102.5).
- **Model is reloaded on every click:** `load_model()` reads the pickle from disk for each prediction. A new Mongo client is also created at import time without error handling.
- **No error handling on DB write:** If MongoDB is unreachable, the app shows a raw error or hangs until it times out.
- **Raw UI text:** The prediction is shown as a NumPy array (`[90.90...]`), and labels have typos ("performnce perdiction", "prediciotn").
- **Simple model:** Only linear relationships are captured. There is no cross-validation, no feature-importance view, and no confidence interval.
- **No automated tests, authentication or logging.**
- **Duplicate file:** `---mongodb_connect.py` is an old copy that contains another cluster's credentials. It should be deleted.

## 9. Future Improvements

1. Move the Mongo URI to `st.secrets` or environment variables, rotate the exposed passwords, and add a `.gitignore` for secrets.
2. Complete and pin `requirements.txt` (for example `streamlit==1.54.0`, `scikit-learn==1.9.0`, `pandas`, `numpy`, `pymongo==4.19.0`).
3. Fix the notebook to use `scaler.transform(x_test)`, retrain, and re-export. Bundle the steps in an sklearn `Pipeline` + `ColumnTransformer` so preprocessing can't drift.
4. Cache the model and DB client with `@st.cache_resource`. Wrap the Mongo insert in `try/except` and show a friendly warning.
5. Limit predictions to 0–100, round them, and display a clean score (for example `Predicted Performance Index: 90.9`). Fix the UI typos.
6. Store a timestamp, model version and the raw "Yes/No" value with each record. Add a dashboard page that reads from MongoDB (prediction history, input distributions).
7. Collect actual results later and use the stored data to monitor drift and retrain on a schedule.
8. Try other models (Ridge/Lasso, Random Forest, Gradient Boosting) with cross-validation, and show feature importance or SHAP explanations to users.
9. Add unit tests (preprocessing, prediction with known inputs) using `pytest`, plus a CI workflow.
10. Containerise with Docker and deploy (Streamlit Community Cloud, Azure App Service, or AWS).
