import pandas as pd

file_path = "dashboard/data/raw/reliance_5y.csv"

df = pd.read_csv(file_path)

# 1. Dataset overview
print("\n--- DATASET INFO ---")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())

# 2. Date range
print("\n--- DATE RANGE ---")
print("Start:", df["Date"].iloc[0])
print("End:", df["Date"].iloc[-1])

# 3. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 4. Duplicate records
print("\n--- DUPLICATES ---")
print("Duplicate rows:", df.duplicated().sum())

# 5. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 6. First and last records
print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- LAST 5 ROWS ---")
print(df.tail())