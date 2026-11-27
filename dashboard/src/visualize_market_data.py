import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dashboard/data/raw/reliance_5y.csv")

df["Date"] = pd.to_datetime(df["Date"])

# 1. Closing price
plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df["Close"])
plt.title("Reliance Industries - Closing Price (5 Years)")
plt.xlabel("Date")
plt.ylabel("Price (INR)")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Trading volume
plt.figure(figsize=(14, 5))
plt.plot(df["Date"], df["Volume"])
plt.title("Reliance Industries - Daily Trading Volume")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.grid(True)
plt.tight_layout()
plt.show()

# 3. Daily returns
df["Daily_Return"] = df["Close"].pct_change() * 100

plt.figure(figsize=(14, 5))
plt.plot(df["Date"], df["Daily_Return"])
plt.title("Daily Percentage Returns")
plt.xlabel("Date")
plt.ylabel("Return (%)")
plt.grid(True)
plt.tight_layout()
plt.show()