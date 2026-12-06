#This is stream lit application for student performance prediction using linear regression model
# every request will be stored in mongodb database for future analysis and model improvement
# every model response will be stored in mongodb database for future analysis and model improvement

import streamlit as st 
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler,LabelEncoder
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi

uri = "mongodb+srv://erbalwant2_db_user:t8ttGFASK3y8IjlK@cluster0.mi6wiob.mongodb.net/?appName=Cluster0"
client = MongoClient(uri, server_api=ServerApi('1'))
db = client['student']
collection = db["student_pred"]

# load_model
# Purpose : Load the trained artifacts saved by the training notebook.
# Input   : None (reads "student_lr_final_model.pkl" from the current working directory).
# Returns : (model, scaler, le)
#           model  -> trained sklearn LinearRegression
#           scaler -> StandardScaler used to scale the 5 input features
#           le     -> LabelEncoder for "Extracurricular Activities" (No -> 0, Yes -> 1)
def load_model():
    with  open("student_lr_final_model.pkl",'rb') as file:
        model,scaler,le=pickle.load(file)
    return model,scaler,le

# preprocesssing_input_data
# Purpose : Prepare raw user input the same way the training data was prepared.
#           1. Encode the Yes/No "Extracurricular Activities" value with the LabelEncoder.
#           2. Turn the dict into a one-row DataFrame (column names must match training).
#           3. Scale all features with the fitted StandardScaler.
# Input   : data   -> dict of the 5 feature values entered by the user
#           scaler -> fitted StandardScaler
#           le     -> fitted LabelEncoder
# Returns : 2D numpy array (1 x 5) of scaled features, ready for model.predict()
# Note    : The value in `data` is replaced in place, so the encoded 0/1 is what
#           is later saved to MongoDB.
def preprocesssing_input_data(data, scaler, le):
    data['Extracurricular Activities']= le.transform([data['Extracurricular Activities']])[0]
    df = pd.DataFrame([data])
    df_transformed = scaler.transform(df)
    return df_transformed

# predict_data
# Purpose : End-to-end prediction for one student: load the model artifacts,
#           preprocess the input and run the Linear Regression model.
# Input   : data -> dict of the 5 feature values entered by the user
# Returns : numpy array with one value, the predicted "Performance Index"
def predict_data(data):
    model,scaler,le = load_model()
    processed_data = preprocesssing_input_data(data,scaler,le)
    prediction = model.predict(processed_data)
    return prediction

# main
# Purpose : Build the Streamlit user interface and handle the prediction flow.
#           1. Show the title and input widgets (hours studied, previous score,
#              extracurricular activity, sleep hours, question papers solved).
#           2. When the "predict-your_score" button is clicked, collect the inputs,
#              call predict_data() and display the result.
#           3. Add the rounded prediction to the record, convert numpy types to
#              plain Python int/float (MongoDB cannot store numpy types) and
#              insert the record into the MongoDB "student.student_pred" collection.
# Input   : None (values come from the Streamlit widgets)
# Returns : None
def main():
    st.title("Student Performance Prediction")
    st.write("Enter your data to get a prediction for your performance")
    
    hour_sutdied = st.number_input("Hours studied",min_value = 1, max_value = 10 , value = 5)
    prvious_score = st.number_input("previous score",min_value = 40, max_value = 100 , value = 70)
    extra = st.selectbox("extra curri activity" , ['Yes',"No"])
    sleeping_hour = st.number_input("sleeping hours",min_value = 4, max_value = 10 , value = 7)
    number_of_peper_solved = st.number_input("number of question paper solved",min_value = 0, max_value = 10 , value = 5)
    
    if st.button("predict-your_score"):
        user_data = {
            "Hours Studied":hour_sutdied,
            "Previous Scores":prvious_score,
            "Extracurricular Activities":extra,
            "Sleep Hours":sleeping_hour,
            "Sample Question Papers Practiced":number_of_peper_solved
        }
        prediction = predict_data(user_data)
        st.success(f"your prediciotn result is {prediction}")
        user_data['prediction'] = round(float(prediction[0]),2)
        user_data = {key: int(value) if isinstance(value, np.integer) else float(value) if isinstance(value, np.floating) else value for key, value in user_data.items()}
        collection.insert_one(user_data)
        
    
if __name__ == "__main__":
    main()
    

