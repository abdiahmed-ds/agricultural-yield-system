
import pandas as pd

# Load the merged agricultural dataset
df = pd.read_csv(
    "data/processed/garissa_agricultural_weather.csv"
)

# Select modelling and audit columns
model_df = df[
    [
        "sub_county",
        "year",
        "rainfall_mm",
        "yield_mt_per_ha",
        "field_area_ha",
        "production_mt",
        "review_status"
    ]
].copy()

# Sort records
model_df = model_df.sort_values(
    ["sub_county", "year"]
).reset_index(drop=True)

# Check dataset
print("\n===== MODELLING DATASET =====")

print("\nFirst 10 records:")
print(model_df.head(10).to_string(index=False))

print("\nDataset shape:", model_df.shape)

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nReview status:")
print(model_df["review_status"].value_counts())

print("\nSub-counties:")
print(model_df["sub_county"].nunique())

print("\nYears:")
print(sorted(model_df["year"].unique()))

# Save prepared dataset
model_df.to_csv(
    "data/processed/garissa_modeling_dataset.csv",
    index=False
)

print("\nModelling dataset saved successfully!")
