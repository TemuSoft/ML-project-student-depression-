# %%
# (1)-(6) Setup, split, and shared preprocessing pipeline
import json
import time
import joblib
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from common import (
    CATEGORICAL_FEATURES, DATA_PATH, MODEL_NAMES, NUMERIC_FEATURES, OUTPUTS_ROOT,
    RANDOM_STATE, TARGET, TARGET_MAPPING, TEST_SIZE,
    build_preprocessor, ensure_dirs, get_train_test_split, load_dataset, split_features_target,
)

OUTPUT_DIR = OUTPUTS_ROOT / "model_development"
MODEL_DIR, REPORT_DIR, STATISTICS_DIR = [OUTPUT_DIR / d for d in ("models", "reports", "statistics")]
ensure_dirs(MODEL_DIR, REPORT_DIR, STATISTICS_DIR)
sns.set_theme(style="whitegrid")

df = load_dataset(DATA_PATH)
X, y = split_features_target(df, encode_target=True)
X_train, X_test, y_train, y_test = get_train_test_split(X, y)
preprocessor = build_preprocessor(sparse_threshold=0)

# %%
# (7)-(10) Define baseline models, train, save models, predictions, and probabilities
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "ANN": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", max_iter=1000, early_stopping=True, random_state=RANDOM_STATE),
    "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
}

trained_models, training_results = {}, []
for name, clf in models.items():
    pipe = Pipeline([("preprocessor", clone(preprocessor)), ("classifier", clf)])
    t0 = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0
    trained_models[name] = pipe
    joblib.dump(pipe, MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")
    training_results.append({
        "Model": name, "Training_Time_Seconds": round(elapsed, 3),
        "Training_Samples": len(X_train), "Testing_Samples": len(X_test), "Status": "Successfully trained",
    })

pd.DataFrame(training_results).to_csv(STATISTICS_DIR / "training_summary.csv", index=False)

predictions = pd.DataFrame({"Actual": y_test}, index=X_test.index)
probabilities = pd.DataFrame(index=X_test.index)
for name, pipe in trained_models.items():
    predictions[name] = pipe.predict(X_test)
    if hasattr(pipe, "predict_proba"):
        probabilities[name] = pipe.predict_proba(X_test)[:, 1]
predictions.to_csv(STATISTICS_DIR / "model_predictions.csv", index=True)
probabilities.to_csv(STATISTICS_DIR / "model_probabilities.csv", index=True)

# %%
# (11) Save training configuration
config = {
    "project": "Student Depression Detection", "dataset": DATA_PATH.name, "target_variable": TARGET,
    "target_mapping": TARGET_MAPPING, "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
    "stratified_split": True, "models": MODEL_NAMES,
    "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
}
(REPORT_DIR / "model_training_configuration.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
print("Baseline training complete.")
