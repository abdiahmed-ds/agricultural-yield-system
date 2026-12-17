
import pandas as pd

# 1. Load raw FAOSTAT dataset
df = pd.read_csv(
    "data/raw/faostat_maize.csv"
)

print("Original dataset shape:", df.shape)

# 2. Select relevant columns
df = df[
    [
        "Area",
        "Item",
        "Element",
        "Year",
        "Value",
        "Unit",
        "Flag Description"
    ]
]

# 3. Verify the observations
df = df[
    (df["Area"] == "Kenya") &
    (df["Item"] == "Maize (corn)") &
    (df["Element"] == "Yield")
].copy()

# 4. Rename columns
df = df.rename(columns={
    "Area": "country",
    "Item": "crop",
    "Element": "measurement",
    "Year": "year",
    "Value": "yield_kg_per_hectare",
    "Unit": "unit",
    "Flag Description": "data_status"
})

# 5. Convert kg/ha into tonnes/ha
df["yield_tonnes_per_hectare"] = (
    df["yield_kg_per_hectare"] / 1000
)

# 6. Sort records by year
df = df.sort_values("year")

# 7. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 8. Check duplicate years
print("\nDuplicate years:", df["year"].duplicated().sum())

# 9. Save cleaned dataset
df.to_csv(
    "data/processed/kenya_maize_yield.csv",
    index=False
)

# 10. Display results
print("\nCleaned dataset:")
print(df.to_string(index=False))

print("\nFinal dataset shape:", df.shape)

print("\nCleaned dataset saved successfully!")
