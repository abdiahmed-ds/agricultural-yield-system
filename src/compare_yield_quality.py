import pandas as pd

# Load merged dataset
df = pd.read_csv(
    "data/processed/garissa_agricultural_weather.csv"
)

# Separate records
normal = df[df["review_status"] == "Normal"]
flagged = df[
    df["review_status"] == "Requires verification"
]

print("\n===== DATA QUALITY COMPARISON =====")

print("\nTotal observations:", len(df))
print("Normal observations:", len(normal))
print("Flagged observations:", len(flagged))

# Compare yield statistics
print("\nYIELD STATISTICS - ALL RECORDS")
print(df["yield_mt_per_ha"].describe().round(2))

print("\nYIELD STATISTICS - NORMAL RECORDS")
print(normal["yield_mt_per_ha"].describe().round(2))

# Compare rainfall-yield correlations
print("\nCORRELATION - ALL RECORDS")
print(
    df["rainfall_mm"].corr(
        df["yield_mt_per_ha"]
    ).round(3)
)

print("\nCORRELATION - NORMAL RECORDS")
print(
    normal["rainfall_mm"].corr(
        normal["yield_mt_per_ha"]
    ).round(3)
)

print("\nFLAGGED OBSERVATIONS")
print(
    flagged[
        ["sub_county", "year", "yield_mt_per_ha"]
    ].to_string(index=False)
)