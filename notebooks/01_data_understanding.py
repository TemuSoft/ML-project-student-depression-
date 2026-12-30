# %%
# Import libraries and configure paths
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from common import DATA_PATH, OUTPUTS_ROOT, TARGET, ensure_dirs, load_dataset, plot_bar_counts, save_plot

OUTPUT_DIR = OUTPUTS_ROOT / "dataset_understanding"
REPORT_DIR, STATS_DIR, PLOT_DIR, DICT_DIR = [
    OUTPUT_DIR / name for name in ("reports", "statistics", "visualizations", "data_dictionary")
]
ensure_dirs(REPORT_DIR, STATS_DIR, PLOT_DIR, DICT_DIR)
sns.set_theme(style="whitegrid")

# %%
# Load dataset and inspect overview
df = load_dataset(DATA_PATH)
print(f"Loaded {df.shape[0]} records, {df.shape[1]} columns, {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
display(df.head())
df.info()

# %%
# Generate data dictionary
descriptions = {
    "Gender": "Gender of the respondent",
    "Age": "Age of the student in years",
    "Family_background": "Economic or class status of the family",
    "Relationship_status": "Romantic relationship status",
    "Marital_status": "Marital status of the respondent",
    "Living_style": "Current living arrangement",
    "Current_semester": "Current academic semester",
    "CGPA": "Cumulative Grade Point Average",
    "friend_circle": "Whether the respondent has an active friend circle",
    "Health_condition": "General physical health condition",
    "Cost_without_study": "Estimated living expenses excluding educational fees",
    "Home_division": "Home region or division of the respondent",
    "Depression": "Target variable indicating recorded depression status",
}
dictionary = pd.DataFrame({
    "Column": df.columns,
    "Description": [descriptions.get(c, "Description requires verification") for c in df.columns],
    "Data_Type": [str(df[c].dtype) for c in df.columns],
    "Unique_Values": [df[c].nunique(dropna=True) for c in df.columns],
    "Missing_Values": [df[c].isna().sum() for c in df.columns],
    "Role": ["Target" if c == TARGET else "Independent Variable" for c in df.columns],
})
display(dictionary)
dictionary.to_csv(DICT_DIR / "data_dictionary.csv", index=False)

# %%
# Numerical statistics, missing values, and duplicates
numeric_df = df.select_dtypes(include=np.number)
numeric_statistics = numeric_df.describe().T
numeric_statistics["median"] = numeric_df.median()
numeric_statistics["mode"] = numeric_df.mode().iloc[0]
numeric_statistics["variance"] = numeric_df.var()
numeric_statistics["missing"] = numeric_df.isna().sum()
numeric_statistics.to_csv(STATS_DIR / "numerical_statistics.csv")

missing_analysis = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": df.isna().sum() / len(df) * 100,
}).sort_values("Missing_Percentage", ascending=False)
missing_analysis.to_csv(STATS_DIR / "missing_value_analysis.csv")

plot_bar_counts(
    missing_analysis["Missing_Percentage"], missing_analysis.index,
    "Missing Values by Column", "Dataset Columns", "Missing Percentage (%)",
    PLOT_DIR / "missing_values.png", figsize=(12, 5), horizontal=False,
    ylim=(0, max(5, missing_analysis["Missing_Percentage"].max() * 1.1)), rotate_x=45, fmt="%.2f",
)

duplicate_count = int(df.duplicated().sum())
print(f"Duplicates: {duplicate_count} ({duplicate_count / len(df) * 100:.2f}%)")

# %%
# Categorical and target distributions
categorical_columns = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
for col in categorical_columns:
    vc = df[col].value_counts().head(20)
    plot_bar_counts(vc.values, vc.index, f"Distribution of {col}", "Number of Records", col, PLOT_DIR / f"{col}_distribution.png")

if TARGET not in df.columns:
    raise ValueError(f"Target variable '{TARGET}' was not found.")
target_summary = pd.DataFrame({
    "Count": df[TARGET].value_counts(dropna=False),
    "Percentage": df[TARGET].value_counts(normalize=True, dropna=False) * 100,
})
target_summary.to_csv(STATS_DIR / "target_distribution.csv")
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x=TARGET, order=df[TARGET].value_counts().index)
plt.title("Distribution of Depression Target Variable")
save_plot(PLOT_DIR / "depression_distribution.png")

# %%
# Numerical histograms and correlation heatmap
for col in numeric_df.columns:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=col, kde=True, bins=20)
    plt.title(f"Distribution of {col}")
    save_plot(PLOT_DIR / f"{col}_histogram.png")

correlation = numeric_df.corr()
correlation.to_csv(STATS_DIR / "correlation_matrix.csv")
plt.figure(figsize=(12, 8))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Numerical Feature Correlation Heatmap")
save_plot(PLOT_DIR / "correlation_heatmap.png")

# %%
# Generate automated summary report
report = f"""# Student Depression Dataset
## Automated Dataset Understanding Report

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 1. Dataset Overview
- Total records: {df.shape[0]:,}
- Total columns: {df.shape[1]}
- Numerical columns: {len(numeric_df.columns)}
- Categorical columns: {len(categorical_columns)}
- Duplicate records: {duplicate_count}
- Total missing values: {int(df.isna().sum().sum())}

## 2. Target Variable
{target_summary.to_markdown()}

## 3. Column Information
{dictionary.to_markdown(index=False)}

## 4. Numerical Statistics
{numeric_statistics.to_markdown()}

## 5. Missing Value Analysis
{missing_analysis.to_markdown()}

## 6. Categorical Features
{", ".join(categorical_columns)}

## 7. Dataset Source
Kaggle: https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset
Original publication: Mendeley Data - Obaidul Haque and Samiul Alom.

## 8. Important Notes
Pre-preprocessing snapshot only. Recorded Depression labels are not clinical diagnoses.
"""
(REPORT_DIR / "dataset_understanding_report.md").write_text(report, encoding="utf-8")
print("Dataset understanding report generated:", REPORT_DIR)
