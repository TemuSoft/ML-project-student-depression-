# %%
# (1) Import libraries and configure paths
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from common import (
    DATA_PATH, OUTPUTS_ROOT, TARGET, TARGET_MAPPING,
    build_preprocessor, ensure_dirs, get_train_test_split, load_dataset, save_plot, split_features_target,
)

OUTPUT_DIR = OUTPUTS_ROOT / "data_preprocessing"
for sub in ("reports", "statistics", "visualizations", "processed_data"):
    ensure_dirs(OUTPUT_DIR / sub)
sns.set_theme(style="whitegrid")

# %%
# (2)-(7) Load, inspect, audit missing/duplicates/outliers
df_original = load_dataset(DATA_PATH)
df = df_original.copy()
print("Shape:", df.shape, "| Duplicates:", int(df.duplicated().sum()))

missing_summary = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (df.isnull().mean() * 100).round(2),
}).sort_values("Missing_Percentage", ascending=False)
missing_summary.to_csv(OUTPUT_DIR / "statistics" / "missing_values_before.csv")

# If duplicates are confirmed to be repeated records rather than legitimate observations, remove them:
# df = df.drop_duplicates().reset_index(drop=True)
# Standardize whitespace where appropriate without blindly lowercasing labels:
# for col in df.select_dtypes(include=["object", "string", "category"]).columns:
#     df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

numeric_columns = df.select_dtypes(include=np.number).columns
for col in numeric_columns:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Outlier Inspection: {col}")
    save_plot(OUTPUT_DIR / "visualizations" / f"{col}_boxplot.png")

# %%
# (8)-(13) Split, preprocess (train-only fit), verify, and save
X, y = split_features_target(df, encode_target=True)
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
X_train, X_test, y_train, y_test = get_train_test_split(X, y)

preprocessor = build_preprocessor(numeric_features, categorical_features, sparse_threshold=0)
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)
cols = preprocessor.get_feature_names_out()

for name, arr, idx in [
    ("X_train_processed.csv", X_train_proc, X_train.index),
    ("X_test_processed.csv", X_test_proc, X_test.index),
]:
    dense = arr.toarray() if hasattr(arr, "toarray") else arr
    out_df = pd.DataFrame(dense, columns=cols, index=idx)
    print(name, "missing:", int(out_df.isnull().sum().sum()))
    out_df.to_csv(OUTPUT_DIR / "processed_data" / name, index=False)

y_train.to_csv(OUTPUT_DIR / "processed_data" / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "processed_data" / "y_test.csv", index=False)
print("Processed datasets saved successfully. Mapping:", TARGET_MAPPING)
