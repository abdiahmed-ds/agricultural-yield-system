
import pandas as pd

# ==========================================
# 1. LOAD SOIL DATASET
# ==========================================

df = pd.read_csv(
    "data/raw/garissa_soil_properties.csv"
)

# ==========================================
# 2. DISPLAY DATASET INFORMATION
# ==========================================

print("\n===== GARISSA SOIL DATASET =====")

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nSoil measurements:")
print(df.to_string(index=False))


# ==========================================
# 3. CHECK MISSING VALUES
# ==========================================

print("\n===== MISSING VALUES =====")

print(df.isnull().sum())


# ==========================================
# 4. CHECK DUPLICATE LOCATIONS
# ==========================================

print("\n===== DUPLICATE SUB-COUNTIES =====")

print(df["sub_county"].duplicated().sum())


# ==========================================
# 5. STATISTICAL SUMMARY
# ==========================================

print("\n===== SOIL STATISTICAL SUMMARY =====")

print(df.describe().round(3))


# ==========================================
# 6. SAVE PROCESSED SOIL DATA
# ==========================================

df.to_csv(
    "data/processed/garissa_soil_cleaned.csv",
    index=False
)

print("\nSoil dataset inspected successfully!")
print("Cleaned dataset saved successfully!")
