
import joblib
import pandas as pd
import streamlit as st


preprocessor = joblib.load('models/preprocessor.pkl')
lin_reg = joblib.load('models/linear_regression.pkl')
knn_reg = joblib.load('models/knn_regression.pkl')
st.title("Student Exam Score Prediction")
st.write("Enter the student's information, then press Predict.")


hours = st.number_input("Hours_Studied", 0, 50, 20)
attendance = st.number_input("Attendance", 0, 100, 80)
sleep = st.number_input("Sleep_Hours", 0, 12, 7)
previous = st.number_input("Previous_Scores", 0, 100, 75)
tutoring = st.number_input("Tutoring_Sessions", 0, 10, 1)
physical = st.number_input("Physical_Activity", 0, 10, 3)


extra = st.selectbox("Extracurricular_Activities", ["Yes", "No"])
internet = st.selectbox("Internet_Access", ["Yes", "No"])
school = st.selectbox("School_Type", ["Public", "Private"])
peer = st.selectbox("Peer_Influence", ["Positive", "Neutral", "Negative"])
disabilities = st.selectbox("Learning_Disabilities", ["No", "Yes"])
gender = st.selectbox("Gender", ["Male", "Female"])


parental_inv = st.selectbox("Parental_Involvement", ["Low", "Medium", "High"])
resources = st.selectbox("Access_to_Resources", ["Low", "Medium", "High"])
motivation = st.selectbox("Motivation_Level", ["Low", "Medium", "High"])
income = st.selectbox("Family_Income", ["Low", "Medium", "High"])
teacher = st.selectbox("Teacher_Quality", ["Low", "Medium", "High"])
parent_edu = st.selectbox("Parental_Education_Level", ["High School", "College", "Postgraduate"])
distance = st.selectbox("Distance_from_Home", ["Near", "Moderate", "Far"])

if st.button("Predict"):

    new_student = pd.DataFrame([{
        'Hours_Studied': hours,
        'Attendance': attendance,
        'Sleep_Hours': sleep,
        'Previous_Scores': previous,
        'Tutoring_Sessions': tutoring,
        'Physical_Activity': physical,
        'Extracurricular_Activities': extra,
        'Internet_Access': internet,
        'School_Type': school,
        'Peer_Influence': peer,
        'Learning_Disabilities': disabilities,
        'Gender': gender,
        'Parental_Involvement': parental_inv,
        'Access_to_Resources': resources,
        'Motivation_Level': motivation,
        'Family_Income': income,
        'Teacher_Quality': teacher,
        'Parental_Education_Level': parent_edu,
        'Distance_from_Home': distance
    }])

 
    X_new = preprocessor.transform(new_student)

    # Predict with both models
    pred_lr = lin_reg.predict(X_new)[0]
    pred_knn = knn_reg.predict(X_new)[0]

    st.success(f"Linear Regression prediction: {pred_lr:.2f}")
    st.success(f"KNN prediction: {pred_knn:.2f}")
