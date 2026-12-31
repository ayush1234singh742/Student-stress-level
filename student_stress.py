"""Student stress prediction (High = 1, Low = 0).

Usage: python student_stress.py [path/to/student-lifestyle-and-stress-dataset.csv]
"""
import sys

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

TARGET = "Stress_Level"
STUDENT_TYPES = {"school": 0, "college": 1, "working_student": 2}


def load_data(path):
    data = pd.read_csv(path).drop_duplicates()
    data["Student_Type"] = data["Student_Type"].str.strip().map(STUDENT_TYPES)
    # Impossible values are treated as missing
    data.loc[data["Study_Hours"] < 0, "Study_Hours"] = np.nan
    data.loc[~data["Attendance"].between(0, 100), "Attendance"] = np.nan
    return data.drop(columns="Month")


def save_eda_plots(data):
    data.hist(figsize=(15, 10))
    plt.tight_layout()
    plt.savefig("histograms.png")
    plt.close()

    plt.figure(figsize=(12, 8))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png")
    plt.close()


def main(path):
    data = load_data(path)
    save_eda_plots(data)

    X = data.drop(columns=TARGET)
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    # Imputing and scaling are fitted on training data only
    pipelines = {
        name: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        for name, model in models.items()
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    cv_scores = {}
    for ax, (name, pipe) in zip(axes.ravel(), pipelines.items()):
        # Choose the model by cross-validation, keeping the test set for the final check
        cv_scores[name] = cross_val_score(pipe, X_train, y_train, cv=5).mean()
        pred = pipe.fit(X_train, y_train).predict(X_test)
        print(f"{name:20s} CV: {cv_scores[name]:.4f}  Test: {accuracy_score(y_test, pred):.4f}")
        sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
                    cbar=False, xticklabels=["Low", "High"],
                    yticklabels=["Low", "High"], ax=ax)
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png")
    plt.close()

    best_name = max(cv_scores, key=cv_scores.get)
    best = pipelines[best_name]
    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, best.predict(X_test)))
    joblib.dump(best, "student_stress_model.pkl")

    # Predict for a new student, using raw (unscaled) values
    new_student = pd.DataFrame([{
        "Student_Type": STUDENT_TYPES["college"],
        "Sleep_Hours": 6.0,
        "Study_Hours": 7.0,
        "Social_Media_Hours": 3.0,
        "Attendance": 80.0,
        "Exam_Pressure": 8.0,
        "Family_Support": 4.0,
    }])[X.columns]
    print("New student:", "High Stress" if best.predict(new_student)[0] == 1 else "Low Stress")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "student-lifestyle-and-stress-dataset.csv")
