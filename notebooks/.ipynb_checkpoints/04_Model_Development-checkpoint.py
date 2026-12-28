# (1) Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import time
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score

import sklearn

print("Scikit-learn version:", sklearn.__version__)

sns.set_theme(style="whitegrid")


# (2) Configure project paths
PROJECT_DIR = Path("..")

DATA_PATH = PROJECT_DIR / "dataset" / "Student_Depression_Dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "model_development"

MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
STATISTICS_DIR = OUTPUT_DIR / "statistics"

for folder in [MODEL_DIR, REPORT_DIR, STATISTICS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

print("Project paths configured successfully.")


# (3) Load and inspect the dataset
df = pd.read_csv(DATA_PATH)

TARGET = "Depression"

print("Dataset shape:", df.shape)

display(df.head())

print("\nTarget distribution:")
display(df[TARGET].value_counts())


# (4) Separate independent and dependent variables
X = df.drop(columns=[TARGET])

y = df[TARGET].map({
    "No": 0,
    "Yes": 1
})

if y.isnull().any():
    raise ValueError("Unexpected target values detected.")

numeric_features = [
    "Age",
    "Current_semester",
    "CGPA",
    "Cost_without_study"
]

categorical_features = [
    "Gender",
    "Family_background",
    "Relationship_status",
    "Marital_status",
    "Living_style",
    "friend_circle",
    "Health_condition",
    "Home_division"
]

print("Independent variables:", X.shape)
print("Dependent variable:", y.shape)

print("\nTarget mapping:")
print("No = 0")
print("Yes = 1")



# (5) Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training dataset:", X_train.shape)
print("Testing dataset:", X_test.shape)

print("\nTraining target proportions:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting target proportions:")
print(y_test.value_counts(normalize=True).round(3))


# (6) Build the preprocessing pipline
# We will use:
# - Median imputation for numerical features.
# - StandardScaler for numerical feature scaling.
# - Most-frequent imputation for categorical features.
# - OneHotEncoder for categorical encoding.
    
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ],
    sparse_threshold=0
)

print("Preprocessing pipeline created successfully.")
# sparse_threshold=0 ensures that the combined feature matrix is dense, which allows Gaussian Naive Bayes to work with the same preprocessing output as the other models.


# (7) Define the five machine learing models
models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Naive Bayes": GaussianNB(),

    "ANN": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=1000,
        early_stopping=True,
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    )
}

print("Five classification algorithms defined.")

for model_name in models:
    print("-", model_name)

#  These are baseline configurations. We will not claim that they are the optimal configurations; hyperparameter tuning and model comparison will come later.


# (8) Train all five models 
trained_models = {}

training_results = []

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    start_time = time.time()

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start_time

    trained_models[model_name] = pipeline

    training_results.append({
        "Model": model_name,
        "Training_Time_Seconds": round(training_time, 3),
        "Training_Samples": len(X_train),
        "Testing_Samples": len(X_test),
        "Status": "Successfully trained"
    })

    print(f"{model_name} training completed.")
    print(f"Training time: {training_time:.3f} seconds")

training_summary = pd.DataFrame(training_results)

display(training_summary)


# (9) Save the trained models
for model_name, pipeline in trained_models.items():

    filename = (
        model_name.lower().replace(" ", "_") + ".joblib"
    )

    model_path = MODEL_DIR / filename

    joblib.dump(pipeline, model_path)

    print(f"Saved: {model_path}")

training_summary.to_csv(
    STATISTICS_DIR / "training_summary.csv",
    index=False
)

print("\nAll models and training information saved.")




# (10) Generate predictions for later evalution
predictions = pd.DataFrame(index=X_test.index)

predictions["Actual"] = y_test

for model_name, pipeline in trained_models.items():

    predictions[model_name] = pipeline.predict(X_test)

predictions.to_csv(
    STATISTICS_DIR / "model_predictions.csv",
    index=True
)

display(predictions.head(10))

#  We will also save predicted probabilities where supported. These will be useful for ROC curves and ROC-AUC in the next milestone.

probabilities = pd.DataFrame(index=X_test.index)

for model_name, pipeline in trained_models.items():

    if hasattr(pipeline, "predict_proba"):

        probabilities[model_name] = (
            pipeline.predict_proba(X_test)[:, 1]
        )

probabilities.to_csv(
    STATISTICS_DIR / "model_probabilities.csv",
    index=True
)

display(probabilities.head())


# (11) Save the training configuration
configuration = {
    "project": "Student Depression Detection",
    "dataset": DATA_PATH.name,
    "target_variable": TARGET,
    "target_mapping": {
        "No": 0,
        "Yes": 1
    },
    "test_size": 0.20,
    "random_state": 42,
    "stratified_split": True,
    "models": list(models.keys()),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}

import json

with open(
    REPORT_DIR / "model_training_configuration.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(configuration, file, indent=4)

print("Training configuration saved.")

