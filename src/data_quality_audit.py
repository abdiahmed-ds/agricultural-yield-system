
import pandas as pd

# Load Garissa agricultural dataset
df = pd.read_csv(
    "data/processed/garissa_maize_production.csv"
)

print("\n===== DATA QUALITY AUDIT =====")

# 1. Dataset dimensions
print("\nDataset shape:")
print(df.shape)

# 2. Missing values
print("\nMissing values:")
print(df.isnull().sum())

# 3. Duplicate records
print("\nDuplicate records:")
print(df.duplicated().sum())

# 4. Check invalid values
print("\nZero or negative field areas:")
print(df[df["field_area_ha"] <= 0])

print("\nNegative production values:")
print(df[df["production_mt"] < 0])

# 5. Identify unusually high yields
review_threshold = 5.0

unusual = df[
    df["yield_mt_per_ha"] > review_threshold
]

print("\n===== OBSERVATIONS REQUIRING REVIEW =====")

print(
    unusual[
        [
            "sub_county",
            "year",
            "field_area_ha",
            "production_mt",
            "yield_mt_per_ha"
        ]
    ].to_string(index=False)
)

# 6. Yield statistics
print("\n===== YIELD STATISTICS =====")

print(
    df["yield_mt_per_ha"].describe()
)

# 7. Average yield by sub-county
print("\n===== AVERAGE YIELD BY SUB-COUNTY =====")

print(
    df.groupby("sub_county")[
        "yield_mt_per_ha"
    ].mean().sort_values(ascending=False)
)

print("\nDATA QUALITY AUDIT COMPLETED")
