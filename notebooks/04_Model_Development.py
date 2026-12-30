# %%
# (1) Import required libraries
import json
import time
import joblib
import sklearn
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from common import (
    DATA_PATH,
    OUTPUTS_ROOT,
    TARGET,
    TARGET_MAPPING,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TEST_SIZE,
    RANDOM_STATE,
    ensure_dirs,
    load_dataset,
    split_features_target,
    get_train_test_split,
    build_preprocessor
)

print("Scikit-learn version:", sklearn.__version__)

sns.set_theme(style="whitegrid")



# %%
# (2) Configure project paths
OUTPUT_DIR = OUTPUTS_ROOT / "model_development"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
STATISTICS_DIR = OUTPUT_DIR / "statistics"

ensure_dirs(MODEL_DIR, REPORT_DIR, STATISTICS_DIR)

print("Project paths configured successfully.")



# %%
# (3) Load and inspect the dataset
df = load_dataset(DATA_PATH)

print("Dataset shape:", df.shape)
display(df.head())

print("\nTarget distribution:")
display(df[TARGET].value_counts())



# %%
# (4) Separate independent and dependent variables
X, y = split_features_target(df, encode_target=True)

print("Independent variables:", X.shape)
print("Dependent variable:", y.shape)

print("\nTarget mapping:")
print("No = 0")
print("Yes = 1")



# %%
# (5) Split the dataset
X_train, X_test, y_train, y_test = get_train_test_split(X, y)

print("Training dataset:", X_train.shape)
print("Testing dataset:", X_test.shape)

print("\nTraining target proportions:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting target proportions:")
print(y_test.value_counts(normalize=True).round(3))



# %%
# (6) Build the preprocessing pipeline
# We will use:
# - Median imputation for numerical features.
# - StandardScaler for numerical feature scaling.
# - Most-frequent imputation for categorical features.
# - OneHotEncoder for categorical encoding.
preprocessor = build_preprocessor(sparse_threshold=0)

print("Preprocessing pipeline created successfully.")
# sparse_threshold=0 ensures that the combined feature matrix is dense, which allows Gaussian Naive Bayes to work with the same preprocessing output as the other models.



# %%
# (7) Define the five machine learning models
models = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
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
        random_state=RANDOM_STATE
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        random_state=RANDOM_STATE
    )
}

print("Five classification algorithms defined.")

for model_name in models:
    print("-", model_name)

# These are baseline configurations. We will not claim that they are the optimal configurations; hyperparameter tuning and model comparison will come later.



# %%
# (8) Train all five models
trained_models = {}
training_results = []

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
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



# %%
# (9) Save the trained models
for model_name, pipeline in trained_models.items():

    filename = model_name.lower().replace(" ", "_") + ".joblib"
    model_path = MODEL_DIR / filename

    joblib.dump(pipeline, model_path)
    print(f"Saved: {model_path}")

training_summary.to_csv(
    STATISTICS_DIR / "training_summary.csv",
    index=False
)

print("\nAll models and training information saved.")



# %%
# (10) Generate predictions for later evaluation
predictions = pd.DataFrame(index=X_test.index)
predictions["Actual"] = y_test

for model_name, pipeline in trained_models.items():
    predictions[model_name] = pipeline.predict(X_test)

predictions.to_csv(
    STATISTICS_DIR / "model_predictions.csv",
    index=True
)

display(predictions.head(10))

# We will also save predicted probabilities where supported. These will be useful for ROC curves and ROC-AUC in the next milestone.
probabilities = pd.DataFrame(index=X_test.index)

for model_name, pipeline in trained_models.items():
    if hasattr(pipeline, "predict_proba"):
        probabilities[model_name] = pipeline.predict_proba(X_test)[:, 1]

probabilities.to_csv(
    STATISTICS_DIR / "model_probabilities.csv",
    index=True
)

display(probabilities.head())



# %%
# (11) Save the training configuration
configuration = {
    "project": "Student Depression Detection",
    "dataset": DATA_PATH.name,
    "target_variable": TARGET,
    "target_mapping": TARGET_MAPPING,
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "stratified_split": True,
    "models": list(models.keys()),
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES
}

with open(
    REPORT_DIR / "model_training_configuration.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(configuration, file, indent=4)

print("Training configuration saved.")
