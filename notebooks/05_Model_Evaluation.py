# (1) Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import joblib
import time
import json

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

sns.set_theme(style="whitegrid")


# (2) Configure project paths
PROJECT_DIR = Path("..")

OUTPUT_DIR = PROJECT_DIR / "outputs" / "model_development"

MODEL_DIR = OUTPUT_DIR / "models"
STATISTICS_DIR = OUTPUT_DIR / "statistics"

EVALUATION_DIR = PROJECT_DIR / "outputs" / "model_evaluation"

REPORT_DIR = EVALUATION_DIR / "reports"
VISUALIZATION_DIR = EVALUATION_DIR / "visualizations"
STATISTICS_OUTPUT = EVALUATION_DIR / "statistics"

for folder in [
    REPORT_DIR,
    VISUALIZATION_DIR,
    STATISTICS_OUTPUT
]:
    folder.mkdir(parents=True, exist_ok=True)

print("Evaluation environment configured.")


# (3) Load predictions and probabilities
predictions = pd.read_csv(
    STATISTICS_DIR / "model_predictions.csv",
    index_col=0
)

probabilities = pd.read_csv(
    STATISTICS_DIR / "model_probabilities.csv",
    index_col=0
)

print("Predictions shape:", predictions.shape)
print("Probabilities shape:", probabilities.shape)

display(predictions.head())


# (4) Load training summary
training_summary = pd.read_csv(
    STATISTICS_DIR / "training_summary.csv"
)

display(training_summary)


# (5) Calculate evaluation metrics
actual = predictions["Actual"]

model_names = [
    "Decision Tree",
    "KNN",
    "Naive Bayes",
    "ANN",
    "SVM"
]

evaluation_results = []

for model_name in model_names:

    predicted = predictions[model_name]

    results = {
        "Model": model_name,

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual, predicted,
            pos_label=1,
            zero_division=0
        ),

        "Recall": recall_score(
            actual, predicted,
            pos_label=1,
            zero_division=0
        ),

        "F1_Score": f1_score(
            actual, predicted,
            pos_label=1,
            zero_division=0
        )
    }

    if model_name in probabilities.columns:

        results["ROC_AUC"] = roc_auc_score(
            actual,
            probabilities[model_name]
        )

    else:
        results["ROC_AUC"] = np.nan

    evaluation_results.append(results)

evaluation_df = pd.DataFrame(evaluation_results)

display(
    evaluation_df.round(4)
)

# Metric interpretation
# - Accuracy: overall correct predictions.
# - Precision: among observations predicted as Yes, how many were actually Yes.
# - Recall: among actual Yes observations, how many were identified.
# - F1-score: balance between precision and recall.
# - ROC-AUC: how well the model separates the two classes across classification thresholds.

# (6) Save evlaution results
evaluation_df.to_csv(
    STATISTICS_OUTPUT / "model_evaluation_metrics.csv",
    index=False
)

print("Evaluation metrics saved.")


# (7) Classification reports
for model_name in model_names:

    print("\n" + "=" * 60)
    print(f"CLASSIFICATION REPORT: {model_name}")
    print("=" * 60)

    report = classification_report(
        actual,
        predictions[model_name],
        target_names=["No", "Yes"],
        zero_division=0
    )

    print(report)

# Save the repors
reports = {}

for model_name in model_names:

    reports[model_name] = classification_report(
        actual,
        predictions[model_name],
        target_names=["No", "Yes"],
        output_dict=True,
        zero_division=0
    )

with open(
    REPORT_DIR / "classification_reports.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(reports, file, indent=4)

print("Classification reports saved.")


# (8) Confusion materics
for model_name in model_names:

    cm = confusion_matrix(
        actual,
        predictions[model_name],
        labels=[0, 1]
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"]
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        VISUALIZATION_DIR / filename,
        dpi=300
    )

    plt.show()

#  Important interpretation: False negatives are actual Yes observations predicted as No. In this academic task, we should pay attention to them when interpreting recall. This is a prediction exercise, not a system for making decisions about individual students.


# (9) Compare evaluuation metrics visually
metrics_to_plot = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC"
]

for metric in metrics_to_plot:

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=evaluation_df,
        x="Model",
        y=metric,
        hue="Model",
        legend=False
    )

    plt.title(f"Model Comparison - {metric}")
    plt.xlabel("Machine Learning Algorithm")
    plt.ylabel(metric)
    plt.ylim(0, 1)

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        VISUALIZATION_DIR / f"{metric.lower()}_comparison.png",
        dpi=300
    )

    plt.show()
#  These charts make it easier to identify differences between the five models.


# (10) ROC cureves
plt.figure(figsize=(9, 7))

for model_name in model_names:

    if model_name not in probabilities.columns:
        continue

    fpr, tpr, thresholds = roc_curve(
        actual,
        probabilities[model_name]
    )

    auc_value = roc_auc_score(
        actual,
        probabilities[model_name]
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_value:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.tight_layout()

plt.savefig(
    VISUALIZATION_DIR / "roc_curve_comparison.png",
    dpi=300
)

plt.show()

#  A higher ROC-AUC generally indicates better class separation, but it does not guarantee that the model performs well at the default classification threshold.


# (11) Compare training time
time_comparison = training_summary[
    ["Model", "Training_Time_Seconds"]
].copy()

display(time_comparison)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=time_comparison,
    x="Model",
    y="Training_Time_Seconds",
    hue="Model",
    legend=False
)

plt.title("Training Time Comparison")
plt.xlabel("Model")
plt.ylabel("Training Time (Seconds)")
plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    VISUALIZATION_DIR / "training_time_comparison.png",
    dpi=300
)

plt.show()

#  Training time can be useful when discussing computational efficiency. It is hardware-dependent, so it should not be treated as a universal performance measure.


# (12) Generate model ranking
#  We will initially rank models by F1-score for the positive class, while also showing recall and ROC-AUC.
ranking = evaluation_df.sort_values(
    by=["F1_Score", "Recall", "ROC_AUC"],
    ascending=False,
    na_position="last"
).reset_index(drop=True)

ranking.insert(
    0,
    "Rank",
    range(1, len(ranking) + 1)
)

display(ranking.round(4))

ranking.to_csv(
    STATISTICS_OUTPUT / "model_ranking.csv",
    index=False
)

# This is a provisional ranking, not a final declaration of the best model. We must consider the project's evaluation priorities and the trade-off between precision and recall.


# (13) Automated evaluation report 
report_path = REPORT_DIR / "model_evaluation_report.md"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Model Evaluation and Comparison Report\n\n")

    file.write("## 1. Overview\n\n")
    file.write(
        "Five supervised classification algorithms were evaluated "
        "using the same held-out test dataset.\n\n"
    )

    file.write("## 2. Evaluation Metrics\n\n")
    file.write(evaluation_df.round(4).to_markdown(index=False))

    file.write("\n\n## 3. Model Ranking\n\n")
    file.write(ranking.round(4).to_markdown(index=False))

    file.write("\n\n## 4. Evaluation Methods\n\n")
    file.write(
        "- Accuracy\n"
        "- Precision for the positive class\n"
        "- Recall for the positive class\n"
        "- F1-score for the positive class\n"
        "- ROC-AUC\n"
        "- Confusion matrices\n"
        "- Training time\n"
    )

    file.write("\n## 5. Interpretation Notes\n\n")
    file.write(
        "- Accuracy should not be used alone because the target classes "
        "are imbalanced.\n"
        "- Precision and recall describe different types of model errors.\n"
        "- ROC-AUC measures discrimination across thresholds.\n"
        "- Training time depends on the computing environment.\n"
        "- These results concern recorded dataset labels, not clinical diagnoses.\n"
        "- Model performance does not establish causal relationships.\n"
    )

print("Evaluation report generated:", report_path)


