"""
predict.py
Run: python predict.py
"""

import os
import pickle
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "03_preprocessing", "artifacts")
MODEL_PATH   = os.path.join(BASE_DIR, "04_modeling", "saved_models", "random_forest.pkl")

# Exact column order from X_train.csv
COLUMNS = [
    'Student_ID', 'Age', 'Gender', 'Family_Income', 'Internet_Access',
    'Study_Hours_per_Day', 'Attendance_Rate', 'Assignment_Delay_Days',
    'Travel_Time_Minutes', 'Part_Time_Job', 'Scholarship', 'Stress_Index',
    'GPA', 'Semester_GPA', 'CGPA', 'Semester', 'Department', 'Parental_Education'
]

# ─────────────────────────────────────────────────────────────────────────────
def load_artifacts():
    scaler         = pickle.load(open(os.path.join(ARTIFACT_DIR, "scaler.pkl"),         "rb"))
    label_encoders = pickle.load(open(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"), "rb"))
    model          = pickle.load(open(MODEL_PATH, "rb"))
    return scaler, label_encoders, model


def get_student_input():
    print("\n" + "=" * 55)
    print("  STUDENT DROPOUT PREDICTION")
    print("=" * 55)
    print("  Enter student information below:")
    print("=" * 55)

    def ask(question, expected_type=float, options=None):
        while True:
            try:
                if options:
                    print(f"  Options: {options}")
                val = input(f"  {question}: ").strip()
                if options and val not in options:
                    print(f"  ⚠  Please enter one of: {options}")
                    continue
                return expected_type(val) if expected_type != str else val
            except ValueError:
                print(f"  ⚠  Invalid input. Please try again.")

    student = {
        "Student_ID"            : ask("Student ID (e.g. 1001)", int),
        "Age"                   : ask("Age (e.g. 20)", int),
        "Gender"                : ask("Gender", str, options=["Male", "Female"]),
        "Family_Income"         : ask("Family Income (monthly, in ETB)", float),
        "Internet_Access"       : ask("Internet Access at Home", str, options=["Yes", "No"]),
        "Study_Hours_per_Day"   : ask("Study Hours per Day (0 - 24)", float),
        "Attendance_Rate"       : ask("Attendance Rate (0 - 100)", float),
        "Assignment_Delay_Days" : ask("Assignment Delay Days (0 - 30)", float),
        "Travel_Time_Minutes"   : ask("Travel Time to Campus (minutes)", float),
        "Part_Time_Job"         : ask("Has Part-Time Job", str, options=["Yes", "No"]),
        "Scholarship"           : ask("Has Scholarship", str, options=["Yes", "No"]),
        "Stress_Index"          : ask("Stress Index (0 - 10)", float),
        "GPA"                   : ask("GPA (0.0 - 4.0)", float),
        "Semester_GPA"          : ask("Semester GPA (0.0 - 4.0)", float),
        "CGPA"                  : ask("CGPA (0.0 - 4.0)", float),
        "Semester"              : ask("Semester (e.g. 1, 2, 3 ...)", int),
        "Department"            : ask("Department (e.g. Information Science)", str),
        "Parental_Education"    : ask("Parental Education", str, options=["None", "Primary", "Secondary", "Bachelor", "Postgraduate"]),
    }
    return student


def preprocess_input(student, scaler, label_encoders):
    df = pd.DataFrame([student])

    # Encode categorical columns using saved encoders
    for col, le in label_encoders.items():
        if col in df.columns:
            val = df[col].astype(str).iloc[0]
            if val in le.classes_:
                df[col] = le.transform(df[col].astype(str))
            else:
                df[col] = le.transform([le.classes_[0]])

    # Arrange columns in exact order as training
    df = df[COLUMNS]

    # Scale using saved scaler
    df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
    return df_scaled


def predict(df_scaled, model):
    prediction  = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]
    return prediction, probability


def display_result(student, prediction, probability):
    dropout_prob    = probability[1] * 100
    no_dropout_prob = probability[0] * 100

    print("\n" + "=" * 55)
    print("  PREDICTION RESULT")
    print("=" * 55)

    if prediction == 1:
        print("  ⚠  RESULT : AT RISK OF DROPOUT")
        print(f"  Dropout probability    : {dropout_prob:.1f}%")
        print(f"  No dropout probability : {no_dropout_prob:.1f}%")
        print()
        print("  Recommended actions:")
        if student["Attendance_Rate"] < 75:
            print("  → Improve attendance rate (currently low)")
        if student["GPA"] < 2.0:
            print("  → Seek academic tutoring (GPA is low)")
        if student["Stress_Index"] > 7:
            print("  → Visit student counseling (high stress)")
        if student["Study_Hours_per_Day"] < 2:
            print("  → Increase daily study hours")
        if student["Part_Time_Job"] == "Yes":
            print("  → Consider reducing work hours during semester")
        if student["Scholarship"] == "No":
            print("  → Apply for available scholarships")
    else:
        print("  ✅  RESULT : NOT AT RISK OF DROPOUT")
        print(f"  Dropout probability    : {dropout_prob:.1f}%")
        print(f"  No dropout probability : {no_dropout_prob:.1f}%")
        print()
        print("  Keep up the good work! 🎓")

    print("=" * 55)


def ask_again():
    again = input("\n  Predict another student? (yes / no): ").strip().lower()
    return again == "yes"


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Loading model and artifacts ...")
    scaler, label_encoders, model = load_artifacts()
    print("  ✓ Model ready")

    while True:
        student          = get_student_input()
        df_scaled        = preprocess_input(student, scaler, label_encoders)
        prediction, prob = predict(df_scaled, model)
        display_result(student, prediction, prob)

        if not ask_again():
            print("\n  Thank you! Goodbye. 👋")
            break