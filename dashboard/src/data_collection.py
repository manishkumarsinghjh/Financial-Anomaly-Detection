import yfinance as yf
import pandas as pd
from pathlib import Path

# Stock selection
ticker = "RELIANCE.NS"

# Download 5 years of daily market data
df = yf.download(
    ticker,
    period="5y",
    interval="1d",
    auto_adjust=False
)

# Handle columns returned by yfinance
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Reset index to make Date a normal column
df.reset_index(inplace=True)

# Save location
output_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
output_dir.mkdir(parents=True, exist_ok=True)

file_path = output_dir / "reliance_5y.csv"

df.to_csv(file_path, index=False)

print("Data downloaded successfully!")
print("Shape:", df.shape)
print("Saved at:", file_path)

print("\nFirst 5 rows:")
print(df.head())