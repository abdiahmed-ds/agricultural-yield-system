
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Garissa County maize production data
data = [
    ["Garissa Township", 2019, 30, 60],
    ["Garissa Township", 2020, 47, 24],
    ["Garissa Township", 2021, 27, 21],
    ["Garissa Township", 2022, 24, 23],
    ["Garissa Township", 2023, 17, 170],

    ["Fafi", 2019, 45, 150],
    ["Fafi", 2020, 27, 15.2],
    ["Fafi", 2021, 23, 13],
    ["Fafi", 2022, 18, 12],
    ["Fafi", 2023, 21, 45],

    ["Balambala", 2019, 45, 150],
    ["Balambala", 2020, 35, 18],
    ["Balambala", 2021, 23, 15],
    ["Balambala", 2022, 15, 13],
    ["Balambala", 2023, 15, 30],

    ["Dadaab", 2019, 30, 100],
    ["Dadaab", 2020, 10, 4],
    ["Dadaab", 2021, 22, 11],
    ["Dadaab", 2022, 17, 9],
    ["Dadaab", 2023, 33, 70],

    ["Lagdera", 2019, 60, 1080],
    ["Lagdera", 2020, 20, 11],
    ["Lagdera", 2021, 10, 5],
    ["Lagdera", 2022, 7, 1],
    ["Lagdera", 2023, 18, 10],

    ["Ijara", 2019, 80, 285],
    ["Ijara", 2020, 20, 18],
    ["Ijara", 2021, 20, 9],
    ["Ijara", 2022, 17, 7],
    ["Ijara", 2023, 27, 20],

    ["Hulugho", 2019, 80, 250],
    ["Hulugho", 2020, 22, 23],
    ["Hulugho", 2021, 20, 10],
    ["Hulugho", 2022, 9, 5],
    ["Hulugho", 2023, 11, 12],
]

# Create DataFrame
columns = [
    "sub_county",
    "year",
    "field_area_ha",
    "production_mt"
]

df = pd.DataFrame(data, columns=columns)

# Calculate agricultural yield
df["yield_mt_per_ha"] = (
    df["production_mt"] / df["field_area_ha"]
)

# Create output directory
output_dir = BASE_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

# Export dataset
output_file = output_dir / "garissa_maize_production.csv"

df.to_csv(output_file, index=False)

# Display results
print("DATA EXTRACTION COMPLETED")
print("-" * 40)

print(df.head(10))

print("\nTotal records:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset saved to:")
print(output_file)
