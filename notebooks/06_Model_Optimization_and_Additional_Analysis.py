# %%
# (1)-(6) Setup, grids, and 5-fold stratified CV configuration
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from common import (
    CATEGORICAL_FEATURES, DATA_PATH, NUMERIC_FEATURES, OUTPUTS_ROOT, RANDOM_STATE, TARGET, TARGET_MAPPING,
    build_preprocessor, compute_classification_metrics, ensure_dirs, get_train_test_split,
    load_dataset, plot_bar_counts, save_plot, split_features_target,
)

OUTPUT_DIR = OUTPUTS_ROOT / "model_optimization"
MODEL_DIR, STATS_DIR, VIS_DIR, REPORT_DIR = [OUTPUT_DIR / d for d in ("models", "statistics", "visualizations", "reports")]
ensure_dirs(MODEL_DIR, STATS_DIR, VIS_DIR, REPORT_DIR)
sns.set_theme(style="whitegrid")

df = load_dataset(DATA_PATH)
X, y = split_features_target(df, encode_target=True)
X_train, X_test, y_train, y_test = get_train_test_split(X, y)
preprocessor = build_preprocessor(sparse_threshold=0)

parameter_grids = {
    "Decision Tree": {"classifier__criterion": ["gini", "entropy"], "classifier__max_depth": [None, 5, 10, 20], "classifier__min_samples_leaf": [1, 2, 5], "classifier__class_weight": [None, "balanced"]},
    "KNN": {"classifier__n_neighbors": [3, 5, 7, 9, 11], "classifier__weights": ["uniform", "distance"], "classifier__p": [1, 2]},
    "Naive Bayes": {"classifier__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]},
    "ANN": {"classifier__hidden_layer_sizes": [(32,), (64, 32), (100,)], "classifier__alpha": [0.0001, 0.001, 0.01], "classifier__learning_rate_init": [0.001, 0.01]},
    "SVM": {"classifier__C": [0.1, 1, 10, 100], "classifier__gamma": ["scale", "auto"], "classifier__kernel": ["rbf"], "classifier__class_weight": [None, "balanced"]},
}
classifiers = {
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "ANN": MLPClassifier(max_iter=1200, early_stopping=True, random_state=RANDOM_STATE),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# %%
# (7)-(11) Tune models, compare vs baseline, and audit overfitting
optimized_models, tuning_rows, eval_rows, overfit_rows = {}, [], [], []
baseline_df = pd.read_csv(OUTPUTS_ROOT / "model_evaluation" / "statistics" / "model_evaluation_metrics.csv")

for name, clf in classifiers.items():
    pipe = Pipeline([("preprocessor", clone(preprocessor)), ("classifier", clf)])
    gs = GridSearchCV(pipe, parameter_grids[name], scoring={"f1": "f1", "precision": "precision", "recall": "recall", "roc_auc": "roc_auc"}, refit="f1", cv=cv, n_jobs=-1, return_train_score=True)
    t0 = time.time()
    gs.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 2)
    best = gs.best_estimator_
    optimized_models[name] = best
    joblib.dump(best, MODEL_DIR / f"{name.lower().replace(' ', '_')}_optimized.joblib")
    tuning_rows.append({
        "Model": name, "Best_CV_F1": gs.best_score_,
        "Best_CV_Precision": gs.cv_results_["mean_test_precision"][gs.best_index_],
        "Best_CV_Recall": gs.cv_results_["mean_test_recall"][gs.best_index_],
        "Best_CV_ROC_AUC": gs.cv_results_["mean_test_roc_auc"][gs.best_index_],
        "Tuning_Time_Seconds": elapsed, "Best_Parameters": gs.best_params_,
    })
    y_pred, y_prob = best.predict(X_test), best.predict_proba(X_test)[:, 1]
    eval_rows.append({"Model": name, **compute_classification_metrics(y_test, y_pred, y_prob)})
    tr_f1 = f1_score(y_train, best.predict(X_train), zero_division=0)
    te_f1 = f1_score(y_test, y_pred, zero_division=0)
    overfit_rows.append({"Model": name, "Training_F1": tr_f1, "Testing_F1": te_f1, "F1_Gap": tr_f1 - te_f1})

tuning_df = pd.DataFrame(tuning_rows)
optimized_df = pd.DataFrame(eval_rows)
overfitting_df = pd.DataFrame(overfit_rows)
tuning_df.to_csv(STATS_DIR / "hyperparameter_tuning_results.csv", index=False)
optimized_df.to_csv(STATS_DIR / "optimized_model_evaluation.csv", index=False)
overfitting_df.to_csv(STATS_DIR / "overfitting_analysis.csv", index=False)
(REPORT_DIR / "best_hyperparameters.json").write_text(json.dumps({r["Model"]: r["Best_Parameters"] for _, r in tuning_df.iterrows()}, indent=4), encoding="utf-8")

comparison_df = optimized_df[["Model", "F1_Score", "ROC_AUC"]].merge(
    baseline_df[["Model", "F1_Score", "ROC_AUC"]], on="Model", suffixes=("_Optimized", "_Baseline")
)
comparison_df["F1_Improvement"] = comparison_df["F1_Score_Optimized"] - comparison_df["F1_Score_Baseline"]
comparison_df.to_csv(STATS_DIR / "baseline_vs_optimized_comparison.csv", index=False)

# %%
# (12)-(17) Association screening, permutation importance, and class-specific metrics
assoc_rows = []
for col in CATEGORICAL_FEATURES:
    tbl = pd.crosstab(df[col], df[TARGET])
    chi2 = chi2_contingency(tbl)[0]
    denom = min(tbl.shape[0] - 1, tbl.shape[1] - 1)
    assoc_rows.append({"Feature": col, "Association_Measure": "Cramer's V", "Value": np.sqrt(chi2 / (tbl.to_numpy().sum() * denom)) if denom > 0 else np.nan})
for col in NUMERIC_FEATURES:
    assoc_rows.append({"Feature": col, "Association_Measure": "Point-biserial correlation", "Value": df[col].corr(df[TARGET].map(TARGET_MAPPING))})
pd.DataFrame(assoc_rows).to_csv(STATS_DIR / "feature_target_associations.csv", index=False)

best_name = tuning_df.loc[tuning_df["Best_CV_F1"].idxmax(), "Model"]
imp = permutation_importance(optimized_models[best_name], X_test, y_test, scoring="f1", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
importance_df = pd.DataFrame({"Feature": X_test.columns, "Importance_Mean": imp.importances_mean, "Importance_Std": imp.importances_std}).sort_values("Importance_Mean", ascending=False)
importance_df.to_csv(STATS_DIR / "permutation_feature_importance.csv", index=False)
plot_bar_counts(importance_df["Importance_Mean"], importance_df["Feature"], f"Permutation Feature Importance - {best_name}", "Mean Reduction in F1-score", "Feature", VIS_DIR / "permutation_feature_importance.png", fmt="%.2f")

class_rows = []
for name, model in optimized_models.items():
    pred = model.predict(X_test)
    rep = classification_report(y_test, pred, output_dict=True, zero_division=0)
    class_rows.append({
        "Model": name, "No_Precision": rep["0"]["precision"], "No_Recall": rep["0"]["recall"],
        "Yes_Precision": rep["1"]["precision"], "Yes_Recall": rep["1"]["recall"], "Yes_F1": rep["1"]["f1-score"],
        "Balanced_Accuracy": balanced_accuracy_score(y_test, pred),
    })
class_df = pd.DataFrame(class_rows)
class_df.to_csv(STATS_DIR / "class_specific_performance.csv", index=False)
plot_bar_counts(class_df["Yes_Recall"], class_df["Model"], "Recall for the Yes Class", "Model", "Recall", VIS_DIR / "positive_class_recall.png", figsize=(9, 5), horizontal=False, ylim=(0, 1), rotate_x=20, fmt="%.2f")

# %%
# (18) Automated optimization report
report = (
    "# Model Optimization Report\n\n"
    "## 1. Baseline Model Results\n\n" + baseline_df.round(4).to_markdown(index=False)
    + "\n\n## 2. Hyperparameter Tuning\n\n" + tuning_df[["Model", "Best_CV_F1", "Best_CV_Precision", "Best_CV_Recall", "Best_CV_ROC_AUC"]].round(4).to_markdown(index=False)
    + "\n\n## 3. Optimized Model Results\n\n" + optimized_df.round(4).to_markdown(index=False)
    + "\n\n## 4. Baseline vs Optimized Comparison\n\n" + comparison_df.round(4).to_markdown(index=False)
    + "\n\n## 5. Overfitting Analysis\n\n" + overfitting_df.round(4).to_markdown(index=False)
    + "\n\n## 6. Feature Importance\n\n" + importance_df.round(4).to_markdown(index=False)
    + "\n\n## 7. Class-Specific Performance\n\n" + class_df.round(4).to_markdown(index=False)
)
(REPORT_DIR / "model_optimization_report.md").write_text(report, encoding="utf-8")
print("Optimization report generated:", REPORT_DIR)
