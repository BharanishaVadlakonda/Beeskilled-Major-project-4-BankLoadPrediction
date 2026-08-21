import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
df = pd.read_csv("Bankloan Prediction dataset.csv")
print("First 5 rows:")
print(df.head())
print("\nDataset shape:")
print(df.shape)
print("\nColumn names:")
print(df.columns)
print("\nDataset information:")
print(df.info())
print("\nStatistical information:")
print(df.describe())
print("\nMissing values:")
print(df.isnull().sum())
print("Number of duplicate rows:")
print(df.duplicated().sum())
df = df.drop_duplicates()
if "Loan_ID" in df.columns:
    df = df.drop("Loan_ID", axis=1)
print(df["Loan_Status"].value_counts())
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]
categorical_columns = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()
numerical_columns = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()
print("Categorical columns:")
print(categorical_columns)
print("\nNumerical columns:")
print(numerical_columns)
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])
preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, categorical_columns),
    ("numerical", numerical_pipeline, numerical_columns)
])
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
loan_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])
loan_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])
loan_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])
loan_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", model)
])
loan_model.fit(X_train, y_train)
y_pred = loan_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:")
print(accuracy)
print("\nAccuracy Percentage:")
print(accuracy * 100)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Approved", "Approved"],
    yticklabels=["Not Approved", "Approved"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Loan Approval Confusion Matrix")
plt.tight_layout()
plt.show()
feature_names = loan_model.named_steps[
    "preprocessor"
].get_feature_names_out()
importances = loan_model.named_steps[
    "classifier"
].feature_importances_
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print("\nFeature Importance:")
print(feature_importance.head(15))
plt.figure(figsize=(10, 6))
sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)
plt.title("Top 10 Important Features")
plt.tight_layout()
plt.show()
joblib.dump(loan_model,"loan_model.pkl")
print("/nModel saved successfully")
new_applicant = pd.DataFrame({
    "Gender": ["Male"],
    "Married": ["Yes"],
    "Dependents": ["1"],
    "Education": ["Graduate"],
    "Self_Employed": ["No"],
    "ApplicantIncome": [5000],
    "CoapplicantIncome": [2000],
    "LoanAmount": [150],
    "Loan_Amount_Term": [360],
    "Credit_History": [1.0],
    "Property_Area": ["Urban"]
})
prediction = loan_model.predict(new_applicant)
print("\nLoan Prediction:")
if prediction[0] == "Y":
    print("Loan Approved")
else:
    print("Loan Not Approved")
probability = loan_model.predict_proba(new_applicant)
print("\nPrediction Probabilities:")
print(probability)  
classes = loan_model.named_steps["classifier"].classes_
for class_name, probability_value in zip(
    classes,
    probability[0]
):
    print(
        class_name,
        "Probability:",
        round(probability_value * 100, 2),
        "%"
    )  