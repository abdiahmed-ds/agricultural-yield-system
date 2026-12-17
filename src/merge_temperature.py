
import pandas as pd

# ==========================================
# 1. LOAD EXISTING DATASETS
# ==========================================

agriculture = pd.read_csv(
    "data/processed/garissa_agricultural_weather.csv"
)

temperature = pd.read_csv(
    "data/processed/garissa_annual_temperature.csv"
)

# ==========================================
# 2. MERGE DATASETS
# ==========================================

df = pd.merge(
    agriculture,
    temperature,
    on=["sub_county", "year"],
    how="inner",
    validate="one_to_one"
)

# ==========================================
# 3. ORGANIZE COLUMNS
# ==========================================

df = df[
    [
        "sub_county",
        "year",
        "field_area_ha",
        "production_mt",
        "yield_mt_per_ha",
        "rainfall_mm",
        "mean_temperature_c",
        "min_temperature_c",
        "max_temperature_c",
        "review_status"
    ]
]

# ==========================================
# 4. DATA QUALITY CHECK
# ==========================================

print("\n===== MERGED AGRICULTURAL DATA =====")

print("Dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nRecords per sub-county:")
print(df.groupby("sub_county").size())

# ==========================================
# 5. SAVE MERGED DATASET
# ==========================================

df.to_csv(
    "data/processed/garissa_agricultural_weather_temperature.csv",
    index=False
)

print("\nAgricultural and temperature data merged successfully!")
