import pandas as pd

# Load maize production data
maize = pd.read_csv(
    "data/processed/garissa_maize_audited.csv"
)

# Load CHIRPS rainfall data
rainfall = pd.read_csv(
    "data/raw/garissa_chirps_annual_rainfall (1).csv"
)

# Ensure year columns have the same data type
maize["year"] = maize["year"].astype(int)
rainfall["year"] = rainfall["year"].astype(int)

# Merge datasets
merged = pd.merge(
    maize,
    rainfall,
    on=["sub_county", "year"],
    how="inner",
    validate="one_to_one"
)

# Rename rainfall column
merged.rename(
    columns={"precipitation": "rainfall_mm"},
    inplace=True
)

# Display results
print("\n===== MERGED AGRICULTURAL DATASET =====")

print(merged.head(10).to_string(index=False))

print("\nDataset shape:", merged.shape)

print("\nMissing values:")
print(merged.isnull().sum())

print("\nRecords per sub-county:")
print(merged.groupby("sub_county").size())

# Save merged dataset
merged.to_csv(
    "data/processed/garissa_agricultural_weather.csv",
    index=False
)

print("\nMerged dataset saved successfully!")