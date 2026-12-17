
import pandas as pd

# ==========================================
# 1. LOAD DAILY WEATHER DATA
# ==========================================

df = pd.read_csv(
    "data/raw/garissa_subcounty_daily_weather.csv"
)

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Extract year
df["year"] = df["date"].dt.year


# ==========================================
# 2. CALCULATE ANNUAL TEMPERATURE
# ==========================================

annual_temperature = (
    df.groupby(["sub_county", "year"])
    .agg(
        mean_temperature_c=("temperature_c", "mean"),
        min_temperature_c=("temperature_c", "min"),
        max_temperature_c=("temperature_c", "max")
    )
    .reset_index()
)


# ==========================================
# 3. DISPLAY RESULTS
# ==========================================

print("\n===== ANNUAL TEMPERATURE SUMMARY =====")

print(
    annual_temperature.round(2).to_string(index=False)
)

print("\nDataset shape:")
print(annual_temperature.shape)

print("\nMissing values:")
print(annual_temperature.isnull().sum())


# ==========================================
# 4. SAVE PROCESSED DATA
# ==========================================

annual_temperature.to_csv(
    "data/processed/garissa_annual_temperature.csv",
    index=False
)

print("\nAnnual temperature dataset saved successfully!")
