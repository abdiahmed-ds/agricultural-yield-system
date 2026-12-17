import pandas as pd

# Load merged dataset
df = pd.read_csv(
    "data/processed/garissa_agricultural_weather.csv"
)

print("\n===== RAINFALL AND MAIZE YIELD ANALYSIS =====")

# Average rainfall and yield by year
print("\nAverage rainfall and yield by year:")

print(
    df.groupby("year")[
        ["rainfall_mm", "yield_mt_per_ha"]
    ].mean().round(2)
)

# Average yield by sub-county
print("\nAverage maize yield by sub-county:")

print(
    df.groupby("sub_county")["yield_mt_per_ha"]
    .median()
    .sort_values(ascending=False)
    .round(2)
)

# Correlation analysis
print("\nCorrelation between rainfall and maize yield:")

correlation = df[
    ["rainfall_mm", "yield_mt_per_ha"]
].corr()

print(correlation.round(3))

print("\nAnalysis completed!")