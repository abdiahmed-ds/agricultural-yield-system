
import pandas as pd

# Load daily weather data
df = pd.read_csv(
    "data/raw/garissa_subcounty_daily_weather.csv"
)

print("\n===== DATASET INFORMATION =====")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\n===== MISSING VALUES =====")

print(df.isnull().sum())

print("\n===== TEMPERATURE INFORMATION =====")

# Display temperature-related columns
temperature_columns = [
    col for col in df.columns
    if "temp" in col.lower() or "t2m" in col.lower()
]

if temperature_columns:
    print("\nTemperature columns:")
    print(df[temperature_columns].describe())
else:
    print("\nNo temperature column identified.")

print("\n===== RECORDS BY SUB-COUNTY =====")

if "sub_county" in df.columns:
    print(df.groupby("sub_county").size())

print("\nInspection completed successfully!")
