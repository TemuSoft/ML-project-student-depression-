"""
common.py
Shared configuration, paths, feature definitions, and reusable data/plotting/evaluation
helpers for the Student Depression Detection ML pipeline.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Project paths
PROJECT_DIR = Path("..")
DATA_PATH = PROJECT_DIR / "dataset" / "Student_Depression_Dataset.csv"
OUTPUTS_ROOT = PROJECT_DIR / "outputs"

# Target and feature definitions
TARGET = "Depression"
TARGET_MAPPING = {"No": 0, "Yes": 1}
MODEL_NAMES = ["Decision Tree", "KNN", "Naive Bayes", "ANN", "SVM"]

NUMERIC_FEATURES = [
    "Age",
    "Current_semester",
    "CGPA",
    "Cost_without_study",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Family_background",
    "Relationship_status",
    "Marital_status",
    "Living_style",
    "friend_circle",
    "Health_condition",
    "Home_division",
]

# Reproducible split settings
TEST_SIZE = 0.20
RANDOM_STATE = 42


def ensure_dirs(*folders):
    """Create output directories automatically."""
    for folder in folders:
        Path(folder).mkdir(parents=True, exist_ok=True)


def load_dataset(data_path=DATA_PATH):
    """Load the dataset CSV after verifying it exists."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Please place the downloaded CSV in the dataset folder."
        )
    return pd.read_csv(data_path)


def split_features_target(df, encode_target=True):
    """Separate independent variables (X) and target variable (y)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].copy()
    if encode_target:
        y = y.map(TARGET_MAPPING)
        if y.isnull().any():
            raise ValueError("Unexpected or missing target labels found.")
    return X, y


def get_train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Create the shared stratified train/test split."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def build_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    sparse_threshold=0,
):
    """
    Build the shared preprocessing pipeline.
    - Median imputation and StandardScaler for numerical features.
    - Most-frequent imputation and OneHotEncoder for categorical features.
    - sparse_threshold=0 ensures dense output for Gaussian Naive Bayes.
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ],
        sparse_threshold=sparse_threshold,
        remainder="drop",
    )


def save_plot(path, figsize=(9, 5), tight=True):
    """Apply tight layout, save at 300 DPI, display, and close."""
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()


def plot_bar_counts(values, labels, title, xlabel, ylabel, out_path, figsize=(10, 5), horizontal=True, ylim=None, rotate_x=0, fmt="%.0f"):
    """Reusable bar chart helper for counts/percentages."""
    plt.figure(figsize=figsize)
    if horizontal:
        ax = sns.barplot(x=values, y=labels, hue=labels, legend=False)
    else:
        ax = sns.barplot(x=labels, y=values, hue=labels, legend=False)
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=3)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(*ylim)
    if rotate_x:
        plt.xticks(rotation=rotate_x, ha="right" if rotate_x >= 30 else "center")
    save_plot(out_path)


def compute_classification_metrics(actual, predicted, probabilities=None):
    """Compute standard binary classification metrics for a single model."""
    row = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, pos_label=1, zero_division=0),
        "Recall": recall_score(actual, predicted, pos_label=1, zero_division=0),
        "F1_Score": f1_score(actual, predicted, pos_label=1, zero_division=0),
    }
    row["ROC_AUC"] = roc_auc_score(actual, probabilities) if probabilities is not None else float("nan")
    return row
