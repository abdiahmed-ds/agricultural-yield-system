
import pandas as pd

# ==========================================
# 1. LOAD DATASETS
# ==========================================

agriculture = pd.read_csv(
    "data/processed/garissa_enhanced_modeling_dataset.csv"
)

soil = pd.read_csv(
    "data/processed/garissa_soil_cleaned.csv"
)

# ==========================================
# 2. MERGE AGRICULTURAL AND SOIL DATA
# ==========================================

df = pd.merge(
    agriculture,
    soil,
    on="sub_county",
    how="left",
    validate="many_to_one"
)

# ==========================================
# 3. DISPLAY MERGED DATASET
# ==========================================

print("\n===== AGRICULTURAL AND SOIL DATASET =====")

print("\nDataset shape:")
print(df.shape)

print("\nFirst five records:")
print(df.head().to_string(index=False))

# ==========================================
# 4. CHECK MISSING VALUES
# ==========================================

print("\n===== MISSING VALUES =====")

print(df.isnull().sum())

# ==========================================
# 5. CHECK RECORDS BY SUB-COUNTY
# ==========================================

print("\n===== RECORDS BY SUB-COUNTY =====")

print(df.groupby("sub_county").size())

# ==========================================
# 6. DISPLAY FINAL COLUMNS
# ==========================================

print("\n===== DATASET COLUMNS =====")

print(df.columns.tolist())

# ==========================================
# 7. SAVE INTEGRATED DATASET
# ==========================================

df.to_csv(
    "data/processed/garissa_complete_agricultural_dataset.csv",
    index=False
)

print("\nAgricultural and soil datasets merged successfully!")

print("Final dataset saved successfully!")
