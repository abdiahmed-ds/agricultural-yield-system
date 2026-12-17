
import pandas as pd

# Load agricultural dataset
df = pd.read_csv(
    "data/processed/garissa_maize_production.csv"
)

# Flag unusual yield observations
df["review_status"] = "Normal"

df.loc[
    df["yield_mt_per_ha"] > 5,
    "review_status"
] = "Requires verification"

# Display flagged records
print("\n===== FLAGGED OBSERVATIONS =====")

print(
    df[df["review_status"] == "Requires verification"]
    .to_string(index=False)
)

# Save audited dataset
df.to_csv(
    "data/processed/garissa_maize_audited.csv",
    index=False
)

print("\nAudited dataset saved successfully!")

print("\nReview status counts:")
print(df["review_status"].value_counts())
