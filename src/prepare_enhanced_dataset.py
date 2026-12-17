
import pandas as pd

# ==========================================
# 1. LOAD MERGED AGRICULTURAL DATA
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_agricultural_weather_temperature.csv"
)

# ==========================================
# 2. SELECT MODEL FEATURES
# ==========================================

model_df = df[
    [
        "sub_county",
        "year",
        "rainfall_mm",
        "mean_temperature_c",
        "max_temperature_c",
        "yield_mt_per_ha",
        "review_status"
    ]
].copy()

# ==========================================
# 3. CHECK DATA QUALITY
# ==========================================

print("\n===== ENHANCED DATASET =====")

print("Dataset shape:", model_df.shape)

print("\nFirst five records:")
print(model_df.head())

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nReview status:")
print(model_df["review_status"].value_counts())

# ==========================================
# 4. SAVE ENHANCED DATASET
# ==========================================

model_df.to_csv(
    "data/processed/garissa_enhanced_modeling_dataset.csv",
    index=False
)

print("\nEnhanced modelling dataset saved successfully!")
