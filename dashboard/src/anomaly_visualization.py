
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dashboard/data/processed/reliance_anomaly_results.csv")

df["Date"] = pd.to_datetime(df["Date"])

# Filter anomalous observations
anomalies = df[df["Prediction"] == -1]

# 1. Closing price with anomaly markers
plt.figure(figsize=(15, 7))

plt.plot(
    df["Date"],
    df["Close"],
    label="Closing Price",
    linewidth=1
)

plt.scatter(
    anomalies["Date"],
    anomalies["Close"],
    color="red",
    label="Detected Anomalies",
    s=45,
    zorder=3
)

plt.title("Reliance Industries - Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Price (INR)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# 2. Volume with anomaly markers
plt.figure(figsize=(15, 6))

plt.plot(
    df["Date"],
    df["Volume"],
    label="Daily Volume",
    linewidth=1
)

plt.scatter(
    anomalies["Date"],
    anomalies["Volume"],
    color="red",
    label="Anomalies",
    s=45,
    zorder=3
)

plt.title("Trading Volume - Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# 3. Print anomaly count and percentage
print("Total records:", len(df))
print("Anomalies:", len(anomalies))
print("Anomaly percentage:",
      round(len(anomalies) / len(df) * 100, 2), "%")
