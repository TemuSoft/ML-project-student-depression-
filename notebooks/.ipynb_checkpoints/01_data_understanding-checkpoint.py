# Import libraries and configure paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datetime import datetime

# Project configuration
DATA_PATH = Path("../dataset/Student_Depression_Dataset.csv")

OUTPUT_DIR = Path("../outputs/dataset_understanding")
REPORT_DIR = OUTPUT_DIR / "reports"
STATS_DIR = OUTPUT_DIR / "statistics"
PLOT_DIR = OUTPUT_DIR / "visualizations"
DICT_DIR = OUTPUT_DIR / "data_dictionary"

# Create output directories automatically
for folder in [REPORT_DIR, STATS_DIR, PLOT_DIR, DICT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("Project environment initialized successfully.")

# Load the dataset
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Please place the downloaded CSV in the dataset folder."
    )

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("-" * 50)

print("Number of records:", df.shape[0])
print("Number of columns:", df.shape[1])

display(df.head())


# Generate dataset overview
print("DATASET INFORMATION")
print("=" * 60)

print("Shape:", df.shape)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn Names:")
for i, column in enumerate(df.columns, 1):
    print(f"{i}. {column}")

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

print("\nMemory Usage:")
print(df.memory_usage(deep=True).sum() / 1024, "KB")


# Genrate data dictionary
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
    "Depression": "Target variable indicating recorded depression status"
}

dictionary = pd.DataFrame({
    "Column": df.columns,
    "Description": [
        descriptions.get(col, "Description requires verification")
        for col in df.columns
    ],
    "Data_Type": [
        str(df[col].dtype) for col in df.columns
    ],
    "Unique_Values": [
        df[col].nunique(dropna=True) for col in df.columns
    ],
    "Missing_Values": [
        df[col].isna().sum() for col in df.columns
    ]
})

dictionary["Role"] = dictionary["Column"].apply(
    lambda x: "Target" if x == "Depression" else "Independent Variable"
)

display(dictionary)

dictionary.to_csv(
    DICT_DIR / "data_dictionary.csv",
    index=False
)


# Numerical statistical analysis
numeric_df = df.select_dtypes(include=np.number)

numeric_statistics = numeric_df.describe().T

numeric_statistics["median"] = numeric_df.median()
numeric_statistics["mode"] = numeric_df.mode().iloc[0]
numeric_statistics["variance"] = numeric_df.var()
numeric_statistics["missing"] = numeric_df.isna().sum()

display(numeric_statistics)

numeric_statistics.to_csv(
    STATS_DIR / "numerical_statistics.csv"
)


# Missing value analysis
missing_analysis = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": (
        df.isna().sum() / len(df) * 100
    )
})

missing_analysis = missing_analysis.sort_values(
    "Missing_Percentage",
    ascending=False
)

display(missing_analysis)

missing_analysis.to_csv(
    STATS_DIR / "missing_value_analysis.csv"
)

plt.figure(figsize=(12, 5))

sns.barplot(
    x=missing_analysis.index,
    y=missing_analysis["Missing_Percentage"]
)

plt.title("Missing Values by Column")
plt.ylabel("Missing Percentage (%)")
plt.xlabel("Dataset Columns")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(PLOT_DIR / "missing_values.png", dpi=300)
plt.show()


# Duplicate record analysis
duplicate_count = df.duplicated().sum()
duplicate_percentage = duplicate_count / len(df) * 100

print("Total records:", len(df))
print("Duplicate records:", duplicate_count)
print("Duplicate percentage:", round(duplicate_percentage, 2), "%")

print("\nDuplicate analysis completed.")


# Categorial features analysis
categorical_columns = df.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()

print("Categorical Columns:")
print(categorical_columns)

for column in categorical_columns:

    print("\n" + "=" * 60)
    print("COLUMN:", column)
    print("=" * 60)

    print("Unique Values:", df[column].nunique())
    print("\nValue Counts:")
    print(df[column].value_counts(dropna=False))

    value_counts = df[column].value_counts().head(20)

    plt.figure(figsize=(10, 5))

    sns.barplot(
        x=value_counts.values,
        y=value_counts.index
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel("Number of Records")
    plt.ylabel(column)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{column}_distribution.png",
        dpi=300
    )

    plt.show()
    
    
    # Target variable analysis
    target = "Depression"

if target not in df.columns:
    raise ValueError("Target variable 'Depression' was not found.")

target_counts = df[target].value_counts(dropna=False)

target_percentages = (
    df[target].value_counts(normalize=True, dropna=False) * 100
)

target_summary = pd.DataFrame({
    "Count": target_counts,
    "Percentage": target_percentages
})

display(target_summary)

target_summary.to_csv(
    STATS_DIR / "target_distribution.csv"
)

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x=target,
    order=df[target].value_counts().index
)

plt.title("Distribution of Depression Target Variable")
plt.xlabel("Depression Class")
plt.ylabel("Number of Students")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "depression_distribution.png",
    dpi=300
)

plt.show()


# Numerical distribution visualization
for column in numeric_df.columns:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=column,
        kde=True,
        bins=20
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{column}_histogram.png",
        dpi=300
    )

    plt.show()
    
    
    # Correlation analysis
    correlation = numeric_df.corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Numerical Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "correlation_heatmap.png",
    dpi=300
)

plt.show()

correlation.to_csv(
    STATS_DIR / "correlation_matrix.csv"
)



# Generate an automated summary report
report = f"""
# Student Depression Dataset
## Automated Dataset Understanding Report

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 1. Dataset Overview

- Total records: {df.shape[0]:,}
- Total columns: {df.shape[1]}
- Numerical columns: {len(numeric_df.columns)}
- Categorical columns: {len(categorical_columns)}
- Duplicate records: {duplicate_count}
- Total missing values: {df.isna().sum().sum()}

## 2. Target Variable

Target variable: Depression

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

Kaggle:
https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset

Original publication:
Mendeley Data - Obaidul Haque and Samiul Alom.

## 8. Important Notes

This report describes the dataset before preprocessing.

No missing-value imputation, duplicate removal, feature encoding,
feature scaling, or model training is performed in this phase.

The dataset's Depression column represents the recorded dataset
label and should not be interpreted as a clinical diagnosis.
"""

with open(
    REPORT_DIR / "dataset_understanding_report.md",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)

print("Dataset understanding report generated successfully.")
print("Output location:", REPORT_DIR)



