
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

# Load modelling dataset
df = pd.read_csv(
    "data/processed/garissa_modeling_dataset.csv"
)

# Use only records marked Normal
df = df[df["review_status"] == "Normal"].copy()

# Select input features
X = df[
    ["year", "rainfall_mm", "sub_county"]
]

# Encode sub-county
X = pd.get_dummies(
    X,
    columns=["sub_county"],
    dtype=int
)

# Prediction target
y = df["yield_mt_per_ha"]

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

# Five-fold cross-validation
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="neg_mean_absolute_error"
)

mae_scores = -scores

print("\n===== RANDOM FOREST MODEL EVALUATION =====")

print("Observations:", len(df))
print("Features:", X.shape[1])

print("\nMAE for each fold:")
print(mae_scores.round(3))

print("\nMean MAE:", round(mae_scores.mean(), 3))
print("Standard deviation:", round(mae_scores.std(), 3))

# Train final exploratory model on all 33 normal records
model.fit(X, y)

# Save model
import joblib

joblib.dump(
    model,
    "data/processed/garissa_yield_model.pkl"
)

print("\nModel saved successfully!")
