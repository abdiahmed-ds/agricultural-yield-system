import pandas as pd

# Load original weather data
df = pd.read_csv(
    "data/raw/garissa_subcounty_daily_weather.csv"
)

# Create review column
df["rainfall_review"] = "Normal"

df.loc[
    df["rainfall_mm"] > 100,
    "rainfall_review"
] = "Cross-check required"

# Display flagged observations
flagged = df[
    df["rainfall_review"] == "Cross-check required"
]

print("\n===== EXTREME RAINFALL REVIEW =====")

print(
    flagged[
        ["date", "sub_county", "rainfall_mm",
         "temperature_c", "rainfall_review"]
    ].sort_values("rainfall_mm", ascending=False)
    .to_string(index=False)
)

# Save separate review dataset
df.to_csv(
    "data/processed/garissa_weather_review.csv",
    index=False
)

print("\nReview dataset saved successfully!")
print("\nReview status counts:")
print(df["rainfall_review"].value_counts())