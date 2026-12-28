# (1) Import libraries and configure paths
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)

sns.set_theme(style="whitegrid")

# Project directories
PROJECT_DIR = Path("..")

DATA_PATH = PROJECT_DIR / "dataset" / "Student_Depression_Dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "exploratory_data_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

(OUTPUT_DIR / "reports").mkdir(exist_ok=True)
(OUTPUT_DIR / "statistics").mkdir(exist_ok=True)
(OUTPUT_DIR / "visualizations").mkdir(exist_ok=True)

print("EDA environment configured successfully.")


# (2) Load and inspect the dataset
df = pd.read_csv(DATA_PATH)

TARGET = "Depression"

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

print("Dataset shape:", df.shape)

display(df.head())

print("\nNumerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)


# (3) Numerical descriptive statistics
numerical_summary = df[numeric_features].describe().T

numerical_summary["median"] = df[numeric_features].median()

numerical_summary["variance"] = df[numeric_features].var()

display(numerical_summary)

numerical_summary.to_csv(
    OUTPUT_DIR / "statistics" / "numerical_summary.csv"
)


# (4) Target variable distribution
target_counts = df[TARGET].value_counts()

target_percentages = (
    df[TARGET].value_counts(normalize=True) * 100
).round(2)

target_summary = pd.DataFrame({
    "Count": target_counts,
    "Percentage": target_percentages
})

display(target_summary)

target_summary.to_csv(
    OUTPUT_DIR / "statistics" / "target_distribution.csv"
)

plt.figure(figsize=(7, 5))

ax = sns.countplot(
    data=df,
    x=TARGET,
    hue=TARGET,
    order=["No", "Yes"],
    legend=False
)

plt.title("Distribution of Depression Labels")
plt.xlabel("Depression")
plt.ylabel("Number of Students")

for container in ax.containers:
    ax.bar_label(container)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "visualizations" / "target_distribution.png",
    dpi=300
)

plt.show()

# (5) Distribution of categorical variables
for column in categorical_features:

    plt.figure(figsize=(9, 5))

    order = df[column].value_counts().index

    ax = sns.countplot(
        data=df,
        y=column,
        hue=column,
        order=order,
        legend=False
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel("Number of Records")
    plt.ylabel(column)

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "visualizations" / f"{column}_distribution.png",
        dpi=300
    )

    plt.show()


# (6) Distribution of numerical variables
for column in numeric_features:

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
        OUTPUT_DIR / "visualizations" / f"{column}_histogram.png",
        dpi=300
    )

    plt.show()

# For Current_semester, a count plot can also be useful because semester values are discrete:
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Current_semester",
    hue="Current_semester",
    order=sorted(df["Current_semester"].unique()),
    legend=False
)

plt.title("Student Distribution by Current Semester")
plt.xlabel("Current Semester")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "visualizations" / "semester_distribution.png",
    dpi=300
)

plt.show()


# (7) Categorical features versus target
for column in categorical_features:

    cross_tab = pd.crosstab(
        df[column],
        df[TARGET],
        normalize="index"
    ) * 100

    display(cross_tab.round(2))

    cross_tab.to_csv(
        OUTPUT_DIR / "statistics" / f"{column}_vs_depression.csv"
    )

    cross_tab.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 5)
    )

    plt.title(f"{column} vs Depression")
    plt.xlabel(column)
    plt.ylabel("Percentage of Records")
    plt.legend(title="Depression", bbox_to_anchor=(1.02, 1))

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "visualizations" / f"{column}_vs_depression.png",
        dpi=300
    )

    plt.show()

# How to interpret these charts:

# Suppose a category has:
# - 60% No
# - 40% Yes
# This means that 40% of the observations in that category have the recorded Yes label.

# It does not mean that belonging to that category causes depression.

# Also, inspect the number of records in each category. A high percentage from a very small group can be misleading.

# (8) Numerical features versus target
for column in numeric_features:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=TARGET,
        y=column,
        hue=TARGET,
        order=["No", "Yes"],
        legend=False
    )

    plt.title(f"{column} vs Depression")
    plt.xlabel("Depression")
    plt.ylabel(column)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "visualizations" / f"{column}_vs_depression_boxplot.png",
        dpi=300
    )

    plt.show()

# What to investigate:
# - Are the median values different between the two groups?
# - Is the distribution spread different?
# - Are there extreme observations?
# - Do the two groups overlap substantially?

# (9) Numerical feature correlation
correlation_matrix = df[numeric_features].corr()

display(correlation_matrix.round(3))

correlation_matrix.to_csv(
    OUTPUT_DIR / "statistics" / "correlation_matrix.csv"
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Numerical Features")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "visualizations" / "correlation_heatmap.png",
    dpi=300
)

plt.show()


# (10) Numerical group comparison
group_summary = df.groupby(TARGET)[numeric_features].agg(
    ["mean", "median", "std", "min", "max"]
)

display(group_summary)

group_summary.to_csv(
    OUTPUT_DIR / "statistics" / "numerical_comparison_by_depression.csv"
)

# (11) Examine relationship status and marital status together
relationship_marital = pd.crosstab(
    df["Relationship_status"],
    df["Marital_status"]
)

display(relationship_marital)

relationship_marital.to_csv(
    OUTPUT_DIR / "statistics" / "relationship_vs_marital_status.csv"
)

plt.figure(figsize=(8, 5))

sns.heatmap(
    relationship_marital,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Relationship Status vs Marital Status")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "visualizations" / "relationship_vs_marital_status.png",
    dpi=300
)

plt.show()


# (12) Generate an automated EDA report
report_path = OUTPUT_DIR / "reports" / "eda_summary_report.md"

target_table = target_summary.to_markdown()

numeric_table = numerical_summary.round(3).to_markdown()

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Exploratory Data Analysis Report\n\n")

    file.write("## 1. Dataset Overview\n\n")
    file.write(f"- Total records: {df.shape[0]}\n")
    file.write(f"- Total columns: {df.shape[1]}\n")
    file.write(f"- Numerical features: {len(numeric_features)}\n")
    file.write(f"- Categorical features: {len(categorical_features)}\n")
    file.write(f"- Target variable: {TARGET}\n\n")

    file.write("## 2. Target Distribution\n\n")
    file.write(target_table + "\n\n")

    file.write("## 3. Numerical Summary\n\n")
    file.write(numeric_table + "\n\n")

    file.write("## 4. Categorical Features\n\n")

    for column in categorical_features:
        file.write(f"### {column}\n\n")
        file.write(df[column].value_counts().to_markdown())
        file.write("\n\n")

    file.write("## 5. EDA Limitations and Notes\n\n")
    file.write(
        "- Results describe this dataset and do not establish causation.\n"
        "- Target labels represent recorded dataset labels, not clinical diagnoses.\n"
        "- Category percentages should be interpreted alongside sample counts.\n"
        "- Numerical correlation does not capture all relationships.\n"
        "- No feature has been removed based solely on EDA findings.\n"
    )

print("EDA report generated:", report_path)

