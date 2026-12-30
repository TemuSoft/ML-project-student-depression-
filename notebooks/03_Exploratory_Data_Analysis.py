# %%
# (1)-(4) Configure EDA, load data, numerical & target summaries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from common import (
    CATEGORICAL_FEATURES, DATA_PATH, NUMERIC_FEATURES, OUTPUTS_ROOT, TARGET,
    ensure_dirs, load_dataset, plot_bar_counts, save_plot,
)

OUTPUT_DIR = OUTPUTS_ROOT / "exploratory_data_analysis"
for sub in ("reports", "statistics", "visualizations"):
    ensure_dirs(OUTPUT_DIR / sub)
sns.set_theme(style="whitegrid")

df = load_dataset(DATA_PATH)
numerical_summary = df[NUMERIC_FEATURES].describe().T
numerical_summary["median"] = df[NUMERIC_FEATURES].median()
numerical_summary["variance"] = df[NUMERIC_FEATURES].var()
numerical_summary.to_csv(OUTPUT_DIR / "statistics" / "numerical_summary.csv")

target_summary = pd.DataFrame({
    "Count": df[TARGET].value_counts(),
    "Percentage": (df[TARGET].value_counts(normalize=True) * 100).round(2),
})
target_summary.to_csv(OUTPUT_DIR / "statistics" / "target_distribution.csv")

plt.figure(figsize=(7, 5))
ax = sns.countplot(data=df, x=TARGET, hue=TARGET, order=["No", "Yes"], legend=False)
for container in ax.containers:
    ax.bar_label(container)
plt.title("Distribution of Depression Labels")
save_plot(OUTPUT_DIR / "visualizations" / "target_distribution.png")

# %%
# (5)-(8) Univariate distributions and bivariate comparisons vs target
for col in CATEGORICAL_FEATURES:
    vc = df[col].value_counts()
    plot_bar_counts(vc.values, vc.index, f"Distribution of {col}", "Number of Records", col, OUTPUT_DIR / "visualizations" / f"{col}_distribution.png", figsize=(9, 5))

    # Interpret percentages alongside group counts; association is not causation.
    cross_tab = pd.crosstab(df[col], df[TARGET], normalize="index") * 100
    cross_tab.to_csv(OUTPUT_DIR / "statistics" / f"{col}_vs_depression.csv")
    cross_tab.plot(kind="bar", stacked=True, figsize=(9, 5))
    plt.title(f"{col} vs Depression")
    plt.legend(title="Depression", bbox_to_anchor=(1.02, 1))
    save_plot(OUTPUT_DIR / "visualizations" / f"{col}_vs_depression.png")

for col in NUMERIC_FEATURES:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=col, kde=True, bins=20)
    plt.title(f"Distribution of {col}")
    save_plot(OUTPUT_DIR / "visualizations" / f"{col}_histogram.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, order=["No", "Yes"], legend=False)
    plt.title(f"{col} vs Depression")
    save_plot(OUTPUT_DIR / "visualizations" / f"{col}_vs_depression_boxplot.png")

plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Current_semester", hue="Current_semester", order=sorted(df["Current_semester"].unique()), legend=False)
plt.title("Student Distribution by Current Semester")
save_plot(OUTPUT_DIR / "visualizations" / "semester_distribution.png")

# %%
# (9)-(12) Correlations, group comparisons, cross-tabs, and report
corr = df[NUMERIC_FEATURES].corr()
corr.to_csv(OUTPUT_DIR / "statistics" / "correlation_matrix.csv")
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Between Numerical Features")
save_plot(OUTPUT_DIR / "visualizations" / "correlation_heatmap.png")

df.groupby(TARGET)[NUMERIC_FEATURES].agg(["mean", "median", "std", "min", "max"]).to_csv(
    OUTPUT_DIR / "statistics" / "numerical_comparison_by_depression.csv"
)

rel_mar = pd.crosstab(df["Relationship_status"], df["Marital_status"])
rel_mar.to_csv(OUTPUT_DIR / "statistics" / "relationship_vs_marital_status.csv")
plt.figure(figsize=(8, 5))
sns.heatmap(rel_mar, annot=True, fmt="d", cmap="Blues")
plt.title("Relationship Status vs Marital Status")
save_plot(OUTPUT_DIR / "visualizations" / "relationship_vs_marital_status.png")

report_path = OUTPUT_DIR / "reports" / "eda_summary_report.md"
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"# Exploratory Data Analysis Report\n\n- Records: {df.shape[0]} | Columns: {df.shape[1]} | Target: {TARGET}\n\n")
    f.write("## Target Distribution\n\n" + target_summary.to_markdown() + "\n\n")
    f.write("## Numerical Summary\n\n" + numerical_summary.round(3).to_markdown() + "\n\n")
    for col in CATEGORICAL_FEATURES:
        f.write(f"### {col}\n\n" + df[col].value_counts().to_markdown() + "\n\n")
    f.write("## Limitations\n- Descriptive associations only; not clinical diagnoses or causation.\n")
print("EDA report generated:", report_path)
