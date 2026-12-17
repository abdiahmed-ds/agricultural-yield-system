
import pandas as pd

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/kenya_maize_yield.csv"
)

# Target variable
yield_data = df["yield_tonnes_per_hectare"]

print("\n===== MAIZE YIELD STATISTICS =====")

print("Mean yield:", yield_data.mean())

print("Median yield:", yield_data.median())

print("Minimum yield:", yield_data.min())

print("Maximum yield:", yield_data.max())

print("Standard deviation:", yield_data.std())

print("\n===== YEARLY YIELD ANALYSIS =====")

print(
    df[["year", "yield_tonnes_per_hectare"]]
    .to_string(index=False)
)

print("\n===== DATASET SUMMARY =====")

print(yield_data.describe())
