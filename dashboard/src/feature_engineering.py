import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finguard_pipeline import engineer_features, MODEL_FEATURES

# Load raw data
df = pd.read_csv("dashboard/data/raw/reliance_5y.csv")

# Date conversion
df, validation = engineer_features(df, "1D")

# Save processed data
output_path = "dashboard/data/processed"
import os
os.makedirs(output_path, exist_ok=True)

df.to_csv(f"{output_path}/reliance_features.csv", index=False)
pd.Series(validation).to_json(f"{output_path}/reliance_validation_report.json", indent=2)

# Display results
print("\nFeature Engineering Completed!")
print("\nNew Features:")
print(df[[
    "Date",
    "Daily_Return",
    "Price_Range",
    "Volume_Change",
    "Volume_Ratio",
    *MODEL_FEATURES
]].tail(10))

print("\nDataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nValidation report:\n", validation)
