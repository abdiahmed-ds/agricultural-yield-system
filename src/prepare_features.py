
import pandas as pd

from sklearn.preprocessing import OneHotEncoder

# Load prepared dataset
df = pd.read_csv(
    "data/processed/garissa_modeling_dataset.csv"
)

# Select input features
X = df[
    [
        "sub_county",
        "year",
        "rainfall_mm"
    ]
]

# Select prediction target
y = df["yield_mt_per_ha"]

# Convert sub-county into numerical features
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

subcounty_encoded = encoder.fit_transform(
    X[["sub_county"]]
)

# Create encoded column names
encoded_columns = encoder.get_feature_names_out(
    ["sub_county"]
)

encoded_df = pd.DataFrame(
    subcounty_encoded,
    columns=encoded_columns
)

# Combine numerical and encoded features
X_final = pd.concat(
    [
        X[["year", "rainfall_mm"]].reset_index(drop=True),
        encoded_df.reset_index(drop=True)
    ],
    axis=1
)

# Display results
print("\n===== FEATURE PREPARATION =====")

print("\nInput features:")
print(X_final.head(10).to_string(index=False))

print("\nFeature columns:")
print(X_final.columns.tolist())

print("\nFeature dataset shape:", X_final.shape)

print("\nPrediction target:")
print(y.head(10).to_string(index=False))

# Save prepared features and target
X_final.to_csv(
    "data/processed/model_features.csv",
    index=False
)

y.to_csv(
    "data/processed/model_target.csv",
    index=False
)

print("\nFeature preparation completed successfully!")
