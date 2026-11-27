
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finguard_pipeline import MODEL_FEATURES, SCALER_VERSION, MODEL_VERSION, model_metadata

from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest

# 1. Load cleaned dataset
df = pd.read_csv("dashboard/data/processed/reliance_model_data.csv")

# 2. Features selected for ML
features = MODEL_FEATURES

X = df[features].copy()

# 3. Scale features
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# 4. Initialize Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42
)

# 5. Train model
model.fit(X_scaled)

# 6. Predict anomalies
# 1 = normal, -1 = anomaly
df["Prediction"] = model.predict(X_scaled)

# 7. Anomaly score
# Lower score = more unusual observation
df["Anomaly_Score"] = model.decision_function(X_scaled)

# 8. Convert prediction to readable labels
df["Status"] = df["Prediction"].map({
    1: "Normal",
    -1: "Anomaly"
})

# 9. Show anomaly records
anomalies = df[df["Prediction"] == -1].copy()

anomalies = anomalies.sort_values(
    "Anomaly_Score",
    ascending=True
)

print("\nModel Training Completed!")
print("Total records:", len(df))
print("Anomalies detected:", len(anomalies))
print("Normal records:", len(df) - len(anomalies))

print("\nTop 20 most unusual records:")
print(
    anomalies[
        ["Date", "Close", "Daily_Return", "Volume_Ratio",
         "Volatility_20", "Anomaly_Score", "Status"]
    ].head(20).to_string(index=False)
)

# 10. Save output
output_dir = "dashboard/data/processed"

df.to_csv(
    f"{output_dir}/reliance_anomaly_results.csv",
    index=False
)

# Save model and scaler
joblib.dump(model, "dashboard/models/isolation_forest.pkl")
joblib.dump(scaler, "dashboard/models/robust_scaler.pkl")
metadata = model_metadata("RELIANCE.NS", "1D", df, 0.02, len(df), "ticker_interval")
with open("dashboard/models/model_metadata.json", "w", encoding="utf-8") as handle:
    json.dump(metadata, handle, indent=2)
print("Model metadata:", metadata)

print("\nResults saved successfully!")
