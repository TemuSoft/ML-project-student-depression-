# %%
# (1)-(6) Load predictions and compute baseline evaluation metrics
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from common import MODEL_NAMES, OUTPUTS_ROOT, compute_classification_metrics, ensure_dirs, plot_bar_counts, save_plot

DEV_STATS = OUTPUTS_ROOT / "model_development" / "statistics"
EVAL_DIR = OUTPUTS_ROOT / "model_evaluation"
REPORT_DIR, VIS_DIR, STATS_OUT = [EVAL_DIR / d for d in ("reports", "visualizations", "statistics")]
ensure_dirs(REPORT_DIR, VIS_DIR, STATS_OUT)
sns.set_theme(style="whitegrid")

predictions = pd.read_csv(DEV_STATS / "model_predictions.csv", index_col=0)
probabilities = pd.read_csv(DEV_STATS / "model_probabilities.csv", index_col=0)
training_summary = pd.read_csv(DEV_STATS / "training_summary.csv")
actual = predictions["Actual"]

eval_rows, reports = [], {}
for name in MODEL_NAMES:
    probs = probabilities[name] if name in probabilities.columns else None
    eval_rows.append({"Model": name, **compute_classification_metrics(actual, predictions[name], probs)})
    reports[name] = classification_report(actual, predictions[name], target_names=["No", "Yes"], output_dict=True, zero_division=0)

evaluation_df = pd.DataFrame(eval_rows)
evaluation_df.to_csv(STATS_OUT / "model_evaluation_metrics.csv", index=False)
(REPORT_DIR / "classification_reports.json").write_text(json.dumps(reports, indent=4), encoding="utf-8")

# %%
# (8)-(12) Confusion matrices, metric/ROC/time plots, and model ranking
for name in MODEL_NAMES:
    cm = confusion_matrix(actual, predictions[name], labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    save_plot(VIS_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png")

for metric in ("Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"):
    plot_bar_counts(
        evaluation_df[metric], evaluation_df["Model"], f"Model Comparison - {metric}",
        "Machine Learning Algorithm", metric, VIS_DIR / f"{metric.lower()}_comparison.png",
        figsize=(9, 5), horizontal=False, ylim=(0, 1), rotate_x=20,
    )

plt.figure(figsize=(9, 7))
for name in MODEL_NAMES:
    if name in probabilities.columns:
        fpr, tpr, _ = roc_curve(actual, probabilities[name])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(actual, probabilities[name]):.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.title("ROC Curve Comparison")
plt.legend()
save_plot(VIS_DIR / "roc_curve_comparison.png")

plot_bar_counts(
    training_summary["Training_Time_Seconds"], training_summary["Model"],
    "Training Time Comparison", "Model", "Training Time (Seconds)",
    VIS_DIR / "training_time_comparison.png", figsize=(9, 5), horizontal=False, rotate_x=20,
)

ranking = evaluation_df.sort_values(by=["F1_Score", "Recall", "ROC_AUC"], ascending=False, na_position="last").reset_index(drop=True)
ranking.insert(0, "Rank", range(1, len(ranking) + 1))
ranking.to_csv(STATS_OUT / "model_ranking.csv", index=False)

# %%
# (13) Automated evaluation report
report = (
    "# Model Evaluation and Comparison Report\n\n"
    "## 1. Evaluation Metrics\n\n" + evaluation_df.round(4).to_markdown(index=False)
    + "\n\n## 2. Model Ranking\n\n" + ranking.round(4).to_markdown(index=False)
    + "\n\n## 3. Notes\n- Recorded dataset labels only; false negatives matter under class imbalance.\n"
)
(REPORT_DIR / "model_evaluation_report.md").write_text(report, encoding="utf-8")
print("Evaluation report generated:", REPORT_DIR)
