
import pandas as pd

# Load agricultural dataset
df = pd.read_csv(
    "data/processed/garissa_modeling_dataset.csv"
)

# Keep records marked Normal
df = df[df["review_status"] == "Normal"].copy()

# 1. Yield statistics by sub-county
print("\n===== MAIZE YIELD BY SUB-COUNTY =====")

yield_summary = df.groupby("sub_county")[
    "yield_mt_per_ha"
].agg(["count", "mean", "median", "min", "max"])

print(yield_summary.round(3))

# 2. Average rainfall by sub-county
print("\n===== RAINFALL BY SUB-COUNTY =====")

rainfall_summary = df.groupby("sub_county")[
    "rainfall_mm"
].mean()

print(rainfall_summary.round(2))

# 3. Annual yield trends
print("\n===== ANNUAL MAIZE YIELD =====")

annual_yield = df.groupby("year")[
    "yield_mt_per_ha"
].agg(["mean", "median"])

print(annual_yield.round(3))

# 4. Annual rainfall trends
print("\n===== ANNUAL RAINFALL =====")

annual_rainfall = df.groupby("year")[
    "rainfall_mm"
].mean()

print(annual_rainfall.round(2))

# Save results
yield_summary.to_csv(
    "data/processed/subcounty_yield_summary.csv"
)

rainfall_summary.to_csv(
    "data/processed/subcounty_rainfall_summary.csv"
)

annual_yield.to_csv(
    "data/processed/annual_yield_summary.csv"
)

annual_rainfall.to_csv(
    "data/processed/annual_rainfall_summary.csv"
)

print("\nAnalysis completed successfully!")
