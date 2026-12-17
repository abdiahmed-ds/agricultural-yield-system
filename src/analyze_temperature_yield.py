
import pandas as pd

# ==========================================
# 1. LOAD MERGED DATASET
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_agricultural_weather_temperature.csv"
)

# Keep normal observations for initial analysis
df = df[df["review_status"] == "Normal"].copy()


# ==========================================
# 2. TEMPERATURE AND YIELD CORRELATION
# ==========================================

print("\n===== TEMPERATURE AND MAIZE YIELD CORRELATION =====")

correlation = df[
    [
        "mean_temperature_c",
        "min_temperature_c",
        "max_temperature_c",
        "rainfall_mm",
        "yield_mt_per_ha"
    ]
].corr()

print(
    correlation["yield_mt_per_ha"]
    .sort_values(ascending=False)
    .round(3)
)


# ==========================================
# 3. AVERAGE TEMPERATURE BY SUB-COUNTY
# ==========================================

print("\n===== AVERAGE TEMPERATURE BY SUB-COUNTY =====")

temperature_summary = df.groupby("sub_county")[
    "mean_temperature_c"
].mean().sort_values()

print(temperature_summary.round(2))


# ==========================================
# 4. ANNUAL TEMPERATURE AND YIELD
# ==========================================

print("\n===== ANNUAL TEMPERATURE AND YIELD =====")

annual_summary = df.groupby("year").agg(
    mean_temperature=("mean_temperature_c", "mean"),
    mean_yield=("yield_mt_per_ha", "mean")
)

print(annual_summary.round(3))


# ==========================================
# 5. SAVE ANALYSIS RESULTS
# ==========================================

temperature_summary.to_csv(
    "data/processed/temperature_by_subcounty.csv"
)

annual_summary.to_csv(
    "data/processed/annual_temperature_yield.csv"
)

print("\nTemperature analysis completed successfully!")
