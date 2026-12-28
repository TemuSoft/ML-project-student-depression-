# (1) Import libraries and load dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)

sns.set_theme(style="whitegrid")

# Project paths
PROJECT_DIR = Path("..")

DATA_PATH = PROJECT_DIR / "dataset" / "Student_Depression_Dataset.csv"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "data_preprocessing"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

(OUTPUT_DIR / "reports").mkdir(exist_ok=True)
(OUTPUT_DIR / "statistics").mkdir(exist_ok=True)
(OUTPUT_DIR / "visualizations").mkdir(exist_ok=True)
(OUTPUT_DIR / "processed_data").mkdir(exist_ok=True)

print("Environment configured successfully.")


# (2) Load the original dataset
# We create df_original as a reference so we can compare the original and processed data.
df_original = pd.read_csv(DATA_PATH)
df = df_original.copy()
print("Original dataset shape:", df.shape)
display(df.head())


# (3)Initial inspection
print("Dataset Information")
print("-" * 50)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nData Types:")
display(df.dtypes.to_frame("Data Type"))

print("\nMissing Values:")
display(df.isnull().sum().to_frame("Missing Values"))

print("\nDuplicate Records:", df.duplicated().sum())

print("\nTarget Distribution:")
display(df["Depression"].value_counts(dropna=False))

# (4) Handle missing values
missing_summary = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (df.isnull().mean() * 100).round(2)
})

missing_summary = missing_summary.sort_values(
    "Missing_Percentage",
    ascending=False
)

display(missing_summary)

missing_summary.to_csv(
    OUTPUT_DIR / "statistics" / "missing_values_before.csv"
)


# (5) Identify and handle duplicates
duplicate_count = df.duplicated().sum()

print("Duplicate records:", duplicate_count)

if duplicate_count > 0:
    display(df[df.duplicated(keep=False)].head(10))

# # If the duplicates are confirmed to be repeated records rather than legitimate repeated observations, remove them:
# df = df.drop_duplicates().reset_index(drop=True)
# print("Shape after duplicate handling:", df.shape)
    
# (6) Validate data types and values
categorical_columns = df.select_dtypes(
    include=["object", "string", "category"]
).columns

for column in categorical_columns:
    print(f"\n{column}")
    print("-" * 40)
    display(df[column].value_counts(dropna=False))

# # Standardize whitespace and letter casing where appropriate
# # Do not automatically convert every category to lowercase. 
# # Preserve meaningful labels and standardize only where the values represent the same category.
# for column in categorical_columns:
#     df[column] = df[column].apply(
#         lambda x: x.strip() if isinstance(x, str) else x
#     )
# print("Whitespace standardization completed.")
    
# (7) Validate numerical values and outliers
numeric_columns = df.select_dtypes(include=np.number).columns
display(df[numeric_columns].describe().T)

# Visualize the numerical distributions
# Important: A value outside the usual range is not automatically an error. 
# For example, an unusual CGPA or living expense may be a valid observation. 
# We should investigate the meaning and source before changing or removing it.
for column in numeric_columns:
    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[column])

    plt.title(f"Outlier Inspection: {column}")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "visualizations" / f"{column}_boxplot.png"
    )

    plt.show()

# (8) Separate features and target
TARGET = "Depression"

X = df.drop(columns=[TARGET])
y = df[TARGET].copy()

print("Features shape:", X.shape)
print("Target shape:", y.shape)

display(y.value_counts(dropna=False))
# Check that the target has only the expected lables
print("Unique target labels:")
print(y.unique())
# If the labels are Yes and No, we can encode them as:
# - No = 0
# - Yes = 1
target_mapping = {
    "No": 0,
    "Yes": 1
}

y = y.map(target_mapping)

if y.isnull().any():
    raise ValueError("Unexpected or missing target labels found.")

print(y.value_counts())


# (9) Identify numerical and categorical features
numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "string", "category", "bool"]
).columns.tolist()

print("Numerical features:")
print(numeric_features)

print("\nCategorical features:")
print(categorical_features)

# (10) Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).round(3))


# (11) Build preprocessing pipeline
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
    remainder="drop"
)

# Fit the preprocessing steps on training data only:
X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Training processed shape:", X_train_processed.shape)
print("Testing processed shape:", X_test_processed.shape)

# (12) Verify preprocessing
feature_names = preprocessor.get_feature_names_out()

X_train_processed_df = pd.DataFrame(
    X_train_processed.toarray()
    if hasattr(X_train_processed, "toarray")
    else X_train_processed,
    columns=feature_names,
    index=X_train.index
)

X_test_processed_df = pd.DataFrame(
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    columns=feature_names,
    index=X_test.index
)

print("Missing values in processed training data:",
      X_train_processed_df.isnull().sum().sum())

print("Missing values in processed testing data:",
      X_test_processed_df.isnull().sum().sum())

display(X_train_processed_df.head())

# (13) Save preprocessed data
X_train_processed_df.to_csv(
    OUTPUT_DIR / "processed_data" / "X_train_processed.csv",
    index=False
)

X_test_processed_df.to_csv(
    OUTPUT_DIR / "processed_data" / "X_test_processed.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "processed_data" / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "processed_data" / "y_test.csv",
    index=False
)

print("Processed datasets saved successfully.")

