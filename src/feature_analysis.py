
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# Load the dataset
df = pd.read_csv(
    "data/processed/garissa_modeling_dataset.csv"
)

# Use records marked Normal
df = df[df["review_status"] == "Normal"].copy()

# Define features and target
X = df[["year", "rainfall_mm", "sub_county"]]
y = df["yield_mt_per_ha"]

# Encode categorical data
preprocessor = ColumnTransformer(
    transformers=[
        (
            "subcounty",
            OneHotEncoder(handle_unknown="ignore"),
            ["sub_county"]
        )
    ],
    remainder="passthrough"
)

# Build Random Forest pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "regressor",
        RandomForestRegressor(
            n_estimators=100,
            max_depth=3,
            random_state=42
        )
    )
])

# Train the model
model.fit(X, y)

# Extract feature importance
feature_names = (
    model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = (
    model.named_steps["regressor"]
    .feature_importances_
)

# Create results table
results = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

results = results.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE ANALYSIS =====")
print(results.to_string(index=False))

# Save results
results.to_csv(
    "data/processed/feature_importance.csv",
    index=False
)

# Examine correlations
print("\n===== CORRELATION WITH MAIZE YIELD =====")

correlations = df[
    ["year", "rainfall_mm", "yield_mt_per_ha"]
].corr(numeric_only=True)

print(correlations["yield_mt_per_ha"].sort_values(
    ascending=False
))

print("\nAnalysis completed successfully!")
