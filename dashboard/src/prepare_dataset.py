import pandas as pd
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finguard_pipeline import MODEL_FEATURES

df = pd.read_csv("dashboard/data/processed/reliance_features.csv")

# Remove infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Features selected for anomaly detection
features = MODEL_FEATURES

# Remove rows where selected features are unavailable
quality_columns = ["Invalid_Price", "Invalid_OHLC", "Missing_or_Invalid_Volume"]
valid_quality = ~df[quality_columns].any(axis=1)
clean_df = df.loc[valid_quality & df[features].notna().all(axis=1)].copy()

# Save cleaned dataset
clean_df.to_csv(
    "dashboard/data/processed/reliance_model_data.csv",
    index=False
)

print("Dataset prepared successfully!")
print("Original rows:", len(df))
print("Clean rows:", len(clean_df))
print("Removed rows:", len(df) - len(clean_df))
print("Rows retained as quality-flagged (not silently deleted):", int((~valid_quality).sum()))

print("\nSelected Features:")
print(clean_df[features].head())

print("\nMissing values after cleaning:")
print(clean_df[features].isnull().sum())
