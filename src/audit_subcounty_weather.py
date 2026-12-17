
import pandas as pd

# Load daily weather data
df = pd.read_csv(
    "data/raw/garissa_subcounty_daily_weather.csv"
)

# Convert weather columns to numeric
weather_columns = ["rainfall_mm", "temperature_c"]

for column in weather_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# Convert date column
df["date"] = pd.to_datetime(df["date"])

print("\n===== WEATHER DATA AUDIT =====")

print("\nDataset shape:")
print(df.shape)

print("\nRecords per sub-county:")
print(df.groupby("sub_county").size())

print("\nMissing values:")
print(df[weather_columns].isna().sum())

print("\nDuplicate sub-county dates:")
print(
    df.duplicated(
        subset=["sub_county", "date"]
    ).sum()
)

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

print("\nWeather statistics:")
print(df[weather_columns].describe())

print("\n===== AUDIT COMPLETED =====")
