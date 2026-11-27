
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finguard_pipeline import investigation_reason

# Load model results
df = pd.read_csv(
    "dashboard/data/processed/reliance_anomaly_results.csv"
)

# Filter anomalies
anomalies = df[df["Prediction"] == -1].copy()

# Investigation rules (initial heuristic thresholds)
def investigate(row):
    return investigation_reason(row)


# Add investigation reason
anomalies["Investigation"] = anomalies.apply(investigate, axis=1)

# Sort: most unusual first
anomalies = anomalies.sort_values(
    "Anomaly_Score",
    ascending=True
)

# Select useful columns
report = anomalies[
    [
        "Date",
        "Close",
        "Daily_Return",
        "Volume",
        "Volume_Ratio",
        "Volatility_20",
        "Anomaly_Score",
        "Investigation"
    ]
]

# Save report
output_path = "dashboard/data/processed/anomaly_investigation_report.csv"
report.to_csv(output_path, index=False)

# Display report
print("\n========== ANOMALY INVESTIGATION REPORT ==========\n")
print("Total anomalies:", len(report))

print(
    report.head(20).to_string(index=False)
)

print("\nReport saved at:", output_path)
