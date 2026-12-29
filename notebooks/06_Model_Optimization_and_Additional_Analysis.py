# (1) Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import json
import time
import joblib

from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    silhouette_score
)

from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans, AgglomerativeClustering

sns.set_theme(style="whitegrid")


# (2) COnfigure paths
PROJECT_DIR = Path("..")

DATA_PATH = PROJECT_DIR / "dataset" / "Student_Depression_Dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "model_optimization"

MODEL_DIR = OUTPUT_DIR / "models"
STATISTICS_DIR = OUTPUT_DIR / "statistics"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"
REPORT_DIR = OUTPUT_DIR / "reports"

for folder in [
    MODEL_DIR,
    STATISTICS_DIR,
    VISUALIZATION_DIR,
    REPORT_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

print("Milestone 6 directories configured.")

# (3) Load dataset and recreate the same split
df = pd.read_csv(DATA_PATH)

TARGET = "Depression"

X = df.drop(columns=[TARGET])

y = df[TARGET].map({
    "No": 0,
    "Yes": 1
})

if y.isnull().any():
    raise ValueError("Unexpected target labels detected.")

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# (4) Define preprocessing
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

print("Preprocessing pipeline ready.")


# What is hyperparameter tuning?
# A machine learning algorithm has settings that control how it learns. These are called hyperparameters.

# For example:
# - Decision Tree: maximum tree depth.
# - KNN: number of nearest neighbors.
# - Naive Bayes: smoothing value.
# - ANN: hidden-layer structure and learning rate.
# - SVM: regularization parameter and kernel coefficient.
# We will use GridSearchCV to test combinations of these settings through stratified five-fold cross-validation.

# Our primary tuning metric will be positive-class F1-score. We will also record precision, recall, and ROC-AUC.


# (5) Define parameter grids
parameter_grids = {
    "Decision Tree": {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [None, 5, 10, 20],
        "classifier__min_samples_leaf": [1, 2, 5],
        "classifier__class_weight": [None, "balanced"]
    },

    "KNN": {
        "classifier__n_neighbors": [3, 5, 7, 9, 11],
        "classifier__weights": ["uniform", "distance"],
        "classifier__p": [1, 2]
    },

    "Naive Bayes": {
        "classifier__var_smoothing": [
            1e-9, 1e-8, 1e-7, 1e-6, 1e-5
        ]
    },

    "ANN": {
        "classifier__hidden_layer_sizes": [
            (32,),
            (64, 32),
            (100,)
        ],
        "classifier__alpha": [0.0001, 0.001, 0.01],
        "classifier__learning_rate_init": [0.001, 0.01]
    },

    "SVM": {
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__gamma": ["scale", "auto"],
        "classifier__kernel": ["rbf"],
        "classifier__class_weight": [None, "balanced"]
    }
}


# (6) Define model estimators
classifiers = {
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "KNN": KNeighborsClassifier(),

    "Naive Bayes": GaussianNB(),

    "ANN": MLPClassifier(
        max_iter=1200,
        early_stopping=True,
        random_state=42
    ),

    "SVM": SVC(
        probability=True,
        random_state=42
    )
}

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("Models and cross-validation strategy configured.")


# (7) Execute hyperparameter tuning
# This cell may take some time, particularly for ANN and SVM.
optimized_models = {}
tuning_results = []

for model_name, classifier in classifiers.items():

    print("\n" + "=" * 60)
    print("Tuning:", model_name)
    print("=" * 60)

    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grids[model_name],
        scoring={
            "f1": "f1",
            "precision": "precision",
            "recall": "recall",
            "roc_auc": "roc_auc"
        },
        refit="f1",
        cv=cv_strategy,
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )

    start_time = time.time()

    grid_search.fit(X_train, y_train)

    elapsed_time = time.time() - start_time

    optimized_models[model_name] = grid_search.best_estimator_

    tuning_results.append({
        "Model": model_name,
        "Best_CV_F1": grid_search.best_score_,
        "Best_CV_Precision": grid_search.cv_results_[
            "mean_test_precision"
        ][grid_search.best_index_],
        "Best_CV_Recall": grid_search.cv_results_[
            "mean_test_recall"
        ][grid_search.best_index_],
        "Best_CV_ROC_AUC": grid_search.cv_results_[
            "mean_test_roc_auc"
        ][grid_search.best_index_],
        "Tuning_Time_Seconds": round(elapsed_time, 2),
        "Best_Parameters": grid_search.best_params_
    })

    print("Best parameters:")
    print(grid_search.best_params_)

    print("Best cross-validation F1:", grid_search.best_score_)
    print("Tuning time:", round(elapsed_time, 2), "seconds")

tuning_df = pd.DataFrame(tuning_results)

display(tuning_df)


# (8) Save tuning results and optimized models
tuning_df.to_csv(
    STATISTICS_DIR / "hyperparameter_tuning_results.csv",
    index=False
)

for model_name, model in optimized_models.items():

    filename = model_name.lower().replace(" ", "_") + "_optimized.joblib"

    joblib.dump(
        model,
        MODEL_DIR / filename
    )

with open(
    REPORT_DIR / "best_hyperparameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            row["Model"]: row["Best_Parameters"]
            for _, row in tuning_df.iterrows()
        },
        file,
        indent=4
    )

print("Optimized models and tuning results saved.")


# Evaluate the optimized models
# (9) Calculate final test metrics
# The optimized model has been selected using training data and cross-validation. Now we evaluate it on the untouched test set.
optimized_predictions = pd.DataFrame(index=X_test.index)

optimized_probabilities = pd.DataFrame(index=X_test.index)

optimized_results = []

for model_name, model in optimized_models.items():

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    optimized_predictions[model_name] = y_pred
    optimized_probabilities[model_name] = y_prob

    optimized_results.append({
        "Model": model_name,

        "Accuracy": accuracy_score(y_test, y_pred),

        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),

        "F1_Score": f1_score(
            y_test, y_pred, zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_test, y_prob
        )
    })

optimized_evaluation = pd.DataFrame(optimized_results)

display(optimized_evaluation.round(4))

optimized_evaluation.to_csv(
    STATISTICS_DIR / "optimized_model_evaluation.csv",
    index=False
)


# (10) Compare baseline and optimized models
# Load baseline results form milestones 5
BASELINE_PATH = (
    PROJECT_DIR
    / "outputs"
    / "model_evaluation"
    / "statistics"
    / "model_evaluation_metrics.csv"
)

baseline_df = pd.read_csv(BASELINE_PATH)

comparison = []

for model_name in optimized_evaluation["Model"]:

    baseline_row = baseline_df[
        baseline_df["Model"] == model_name
    ].iloc[0]

    optimized_row = optimized_evaluation[
        optimized_evaluation["Model"] == model_name
    ].iloc[0]

    comparison.append({
        "Model": model_name,

        "Baseline_F1": baseline_row["F1_Score"],

        "Optimized_F1": optimized_row["F1_Score"],

        "F1_Improvement": (
            optimized_row["F1_Score"]
            - baseline_row["F1_Score"]
        ),

        "Baseline_ROC_AUC": baseline_row["ROC_AUC"],

        "Optimized_ROC_AUC": optimized_row["ROC_AUC"]
    })

comparison_df = pd.DataFrame(comparison)

display(comparison_df.round(4))

comparison_df.to_csv(
    STATISTICS_DIR / "baseline_vs_optimized_comparison.csv",
    index=False
)

#  A positive F1 improvement means the optimized version performed better on the test set than its baseline version. A negative value means its test F1-score decreased.


# Investigate overfitting and possible leakage
# This is especially important because the baseline Decision Tree achieved 99.66% accuracy.
# (11) Compare training and testing performance
overfitting_results = []

for model_name, model in optimized_models.items():

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_f1 = f1_score(
        y_train,
        train_predictions,
        zero_division=0
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    overfitting_results.append({
        "Model": model_name,
        "Training_F1": train_f1,
        "Testing_F1": test_f1,
        "F1_Gap": train_f1 - test_f1
    })

overfitting_df = pd.DataFrame(overfitting_results)

display(overfitting_df.round(4))

overfitting_df.to_csv(
    STATISTICS_DIR / "overfitting_analysis.csv",
    index=False
)

# Interpretation:
# - A small training/testing gap is generally encouraging.
# - A very high training score and substantially lower testing score may indicate overfitting.
# - A small gap alone does not prove that there is no data leakage.



# (12) Investigate features with string target relationships
# We will examine how much the target distribution varies across each categorical feature and how strongly each numerical feature is associated with the binary target.
association_results = []

for column in categorical_features:

    table = pd.crosstab(
        df[column],
        df[TARGET]
    )

    # Cramér's V
    from scipy.stats import chi2_contingency

    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, k = table.shape

    denominator = min(r - 1, k - 1)

    cramers_v = (
        np.sqrt(chi2 / (n * denominator))
        if denominator > 0 else np.nan
    )

    association_results.append({
        "Feature": column,
        "Association_Measure": "Cramer's V",
        "Value": cramers_v
    })

for column in numeric_features:

    correlation = df[column].corr(
        df[TARGET].map({"No": 0, "Yes": 1})
    )

    association_results.append({
        "Feature": column,
        "Association_Measure": "Point-biserial correlation",
        "Value": correlation
    })

association_df = pd.DataFrame(association_results)

display(association_df.round(4))

association_df.to_csv(
    STATISTICS_DIR / "feature_target_associations.csv",
    index=False
)

# These measures indicate association, not causation. They are screening tools, not proof of leakage. We still need to investigate how each feature was collected and whether it could encode the target itself.



# Feature importance and interpretation
# We want to understand which input features contribute most to the model's predictions.

# For this, we will use permutation importance. It measures how much a model's performance changes when the values of one feature are shuffled.

# We will use the model with the highest cross-validation F1-score, rather than automatically selecting the Decision Tree.

# (13) Select the best cross-validation model
best_model_name = tuning_df.loc[
    tuning_df["Best_CV_F1"].idxmax(),
    "Model"
]

best_model = optimized_models[best_model_name]

print("Best model based on cross-validation:", best_model_name)


# (14) Calculate permutation importance
importance_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance_Mean": importance_result.importances_mean,
    "Importance_Std": importance_result.importances_std
})

importance_df = importance_df.sort_values(
    "Importance_Mean",
    ascending=False
)

display(importance_df)

importance_df.to_csv(
    STATISTICS_DIR / "permutation_feature_importance.csv",
    index=False
)


# (15) Visualize features importance
fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=importance_df,
    x="Importance_Mean",
    y="Feature",
    ax=ax
)

ax.set_title(
    f"Permutation Feature Importance - {best_model_name}"
)

ax.set_xlabel("Mean Reduction in F1-score")
ax.set_ylabel("Feature")

fig.tight_layout()

fig.savefig(
    VISUALIZATION_DIR / "permutation_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# Interpretation:
# - Higher positive importance means the feature contributes more to the model's predictive performance.
# - Values close to zero suggest little measurable contribution in this test set.
# - Negative values can occur due to sampling variability or because shuffling happens to improve performance.
# This is predictive importance, not evidence that a feature causes the target outcome.


# Class imbalance investigation
# Our target distribution is:
# - No: 73.07%
# - Yes: 26.93%
# This means the dataset is imbalanced.

# We will investigate whether the models identify the minority class adequately.


# (16) Compare class-specific performance 
from sklearn.metrics import balanced_accuracy_score

class_performance = []

for model_name, model in optimized_models.items():

    predicted = model.predict(X_test)

    report = classification_report(
        y_test,
        predicted,
        output_dict=True,
        zero_division=0
    )

    class_performance.append({
        "Model": model_name,
        "No_Precision": report["0"]["precision"],
        "No_Recall": report["0"]["recall"],
        "Yes_Precision": report["1"]["precision"],
        "Yes_Recall": report["1"]["recall"],
        "Yes_F1": report["1"]["f1-score"],
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, predicted
        )
    })

class_performance_df = pd.DataFrame(class_performance)

display(class_performance_df.round(4))

class_performance_df.to_csv(
    STATISTICS_DIR / "class_specific_performance.csv",
    index=False
)


# (17) Visualize positive-class recall
fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=class_performance_df,
    x="Model",
    y="Yes_Recall",
    hue="Model",
    legend=False,
    ax=ax
)

ax.set_title("Recall for the Yes Class")
ax.set_xlabel("Model")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)

ax.tick_params(axis="x", rotation=20)
fig.tight_layout()

fig.savefig(
    VISUALIZATION_DIR / "positive_class_recall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# We already tested class_weight="balanced" as part of the Decision Tree and SVM searches. The comparison above helps us see whether the optimized models are identifying the Yes class effectively.

# We will not automatically apply SMOTE or remove observations. Those techniques should only be introduced if the results justify them, and any resampling must occur within training folds only.


# Unsupervised learning – K-means clustering
# Your course includes K-means clustering, so we will now apply it as a separate exploratory exercise.

# Objective: Investigate whether student observations form groups based on their input characteristics, without using the Depression target to create the clusters.

# (18) prepare clustering data
clustering_preprocessor = clone(preprocessor)

X_cluster = clustering_preprocessor.fit_transform(X_train)

print("Clustering data shape:", X_cluster.shape)


# (19) Determine a suitable number of clusters
# We will use the elbow method and silhouette score.
inertia_values = []
silhouette_values = []

cluster_range = range(2, 7)

for k in cluster_range:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_cluster)

    inertia_values.append(kmeans.inertia_)

    silhouette_values.append(
        silhouette_score(
            X_cluster,
            cluster_labels
        )
    )

cluster_results = pd.DataFrame({
    "Number_of_Clusters": list(cluster_range),
    "Inertia": inertia_values,
    "Silhouette_Score": silhouette_values
})

display(cluster_results)

cluster_results.to_csv(
    STATISTICS_DIR / "kmeans_cluster_selection.csv",
    index=False
)


# (20) Elbow method visualization
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    cluster_results["Number_of_Clusters"],
    cluster_results["Inertia"],
    marker="o"
)

ax.set_title("K-means Elbow Method")
ax.set_xlabel("Number of Clusters")
ax.set_ylabel("Inertia")

fig.tight_layout()

fig.savefig(
    VISUALIZATION_DIR / "kmeans_elbow.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)



# (21) Silhouette score visualization
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    cluster_results["Number_of_Clusters"],
    cluster_results["Silhouette_Score"],
    marker="o"
)

ax.set_title("K-means Silhouette Score")
ax.set_xlabel("Number of Clusters")
ax.set_ylabel("Silhouette Score")

fig.tight_layout()

fig.savefig(
    VISUALIZATION_DIR / "kmeans_silhouette.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)



# (22) Train the selected K-means model
# For this initial exploratory run, we will select the cluster count with the highest silhouette score.
best_k = int(
    cluster_results.loc[
        cluster_results["Silhouette_Score"].idxmax(),
        "Number_of_Clusters"
    ]
)

kmeans_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans_model.fit_predict(X_cluster)

print("Selected number of clusters:", best_k)

print(
    pd.Series(cluster_labels).value_counts().sort_index()
)

joblib.dump(
    {
        "preprocessor": clustering_preprocessor,
        "model": kmeans_model
    },
    MODEL_DIR / "kmeans_clustering.joblib"
)


# (23) Examine cluster characteristics 
# We will describe the original training observations according to their assigned clusters.
clustered_data = X_train.copy()

clustered_data["Cluster"] = cluster_labels

cluster_profiles = clustered_data.groupby(
    "Cluster"
)[numeric_features].mean()

display(cluster_profiles.round(2))

cluster_profiles.to_csv(
    STATISTICS_DIR / "kmeans_cluster_profiles.csv"
)

#  We can also examine the recorded target distribution inside the clusters after clustering has finished. This is only for interpretation; the target was not used to generate the clusters.

clustered_data["Depression"] = y_train

cluster_target_distribution = pd.crosstab(
    clustered_data["Cluster"],
    clustered_data["Depression"],
    normalize="index"
) * 100

display(cluster_target_distribution.round(2))

cluster_target_distribution.to_csv(
    STATISTICS_DIR / "kmeans_cluster_target_distribution.csv"
)


# Unsupervised learning – Hierarchical clustering
# Hierarchical clustering is another unsupervised technique in your course.

# It creates a hierarchy of groups based on the similarity of observations.

# Because hierarchical clustering can be computationally expensive with thousands of records, we will use a reproducible sample of 1,000 training observations.



# (24) Prepare a sample
sample_size = min(1000, len(X_train))

sample_indices = X_train.sample(
    n=sample_size,
    random_state=42
).index

X_hierarchical = X_cluster[
    X_train.index.get_indexer(sample_indices)
]

print("Hierarchical clustering sample:", X_hierarchical.shape)


# (25) Evaluate different cluster counts
hierarchical_results = []

for k in range(2, 7):

    hierarchical_model = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    )

    labels = hierarchical_model.fit_predict(
        X_hierarchical
    )

    score = silhouette_score(
        X_hierarchical,
        labels
    )

    hierarchical_results.append({
        "Number_of_Clusters": k,
        "Silhouette_Score": score
    })

hierarchical_df = pd.DataFrame(hierarchical_results)

display(hierarchical_df)

hierarchical_df.to_csv(
    STATISTICS_DIR / "hierarchical_clustering_results.csv",
    index=False
)



# (26) Visualize hierarchical clustering results
fig, ax = plt.subplots(figsize=(8, 5))

sns.lineplot(
    data=hierarchical_df,
    x="Number_of_Clusters",
    y="Silhouette_Score",
    marker="o",
    ax=ax
)

ax.set_title("Hierarchical Clustering Comparison")
ax.set_xlabel("Number of Clusters")
ax.set_ylabel("Silhouette Score")

fig.tight_layout()

fig.savefig(
    VISUALIZATION_DIR / "hierarchical_clustering_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# (27) Fit and save the selected hierachical model
best_hierarchical_k = int(
    hierarchical_df.loc[
        hierarchical_df["Silhouette_Score"].idxmax(),
        "Number_of_Clusters"
    ]
)

hierarchical_model = AgglomerativeClustering(
    n_clusters=best_hierarchical_k,
    linkage="ward"
)

hierarchical_labels = hierarchical_model.fit_predict(
    X_hierarchical
)

hierarchical_output = pd.DataFrame({
    "Original_Index": sample_indices,
    "Cluster": hierarchical_labels
})

hierarchical_output.to_csv(
    STATISTICS_DIR / "hierarchical_cluster_assignments.csv",
    index=False
)

print(
    "Selected hierarchical cluster count:",
    best_hierarchical_k
)


# Generate the Milestone 6 report
# (28) Automated summary report

report_path = REPORT_DIR / "milestone_6_report.md"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Milestone 6: Model Optimization and Additional Analysis\n\n")

    file.write("## 1. Baseline Model Results\n\n")
    file.write(baseline_df.round(4).to_markdown(index=False))

    file.write("\n\n## 2. Hyperparameter Tuning\n\n")
    file.write(
        tuning_df[
            [
                "Model",
                "Best_CV_F1",
                "Best_CV_Precision",
                "Best_CV_Recall",
                "Best_CV_ROC_AUC"
            ]
        ].round(4).to_markdown(index=False)
    )

    file.write("\n\n## 3. Optimized Model Results\n\n")
    file.write(
        optimized_evaluation.round(4).to_markdown(index=False)
    )

    file.write("\n\n## 4. Baseline vs Optimized Models\n\n")
    file.write(
        comparison_df.round(4).to_markdown(index=False)
    )

    file.write("\n\n## 5. Overfitting Investigation\n\n")
    file.write(
        overfitting_df.round(4).to_markdown(index=False)
    )

    file.write("\n\n## 6. Feature Importance\n\n")
    file.write(
        importance_df.round(4).to_markdown(index=False)
    )

    file.write("\n\n## 7. Class-Specific Performance\n\n")
    file.write(
        class_performance_df.round(4).to_markdown(index=False)
    )

    file.write("\n\n## 8. K-means Clustering\n\n")
    file.write(cluster_results.round(4).to_markdown(index=False))

    file.write("\n\n## 9. Hierarchical Clustering\n\n")
    file.write(hierarchical_df.round(4).to_markdown(index=False))

    file.write("\n\n## 10. Limitations\n\n")
    file.write(
        "- Findings describe the supplied dataset and do not establish causation.\n"
        "- Clustering was performed without using the target variable.\n"
        "- Hierarchical clustering used a sample of training observations.\n"
        "- Feature importance represents predictive contribution, not causality.\n"
        "- Results require careful interpretation and independent validation.\n"
    )

print("Milestone 6 report generated:", report_path)
