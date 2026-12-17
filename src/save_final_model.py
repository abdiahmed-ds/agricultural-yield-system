
import os
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge

# ==========================================
# 1. LOAD AGRICULTURAL DATA
# ==========================================

data_path = (
    "data/processed/"
    "garissa_complete_agricultural_dataset.csv"
)

df = pd.read_csv(data_path)

# Exclude records requiring verification
df = df[
    df["review_status"] == "Normal"
].copy()

print("\n===== FINAL MODEL TRAINING =====")

print("Training observations:", len(df))

# ==========================================
# 2. DEFINE FEATURES AND TARGET
# ==========================================

categorical_features = [
    "sub_county"
]

numerical_features = [
    "year",
    "rainfall_mm",
    "mean_temperature_c",
    "max_temperature_c",
    "soil_ph",
    "organic_carbon_g_kg",
    "clay_percent",
    "sand_percent",
    "total_nitrogen_g_kg"
]

features = categorical_features + numerical_features

X = df[features]

y = df["yield_mt_per_ha"]

# ==========================================
# 3. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "subcounty",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        )
    ]
)

# ==========================================
# 4. BUILD RIDGE REGRESSION PIPELINE
# ==========================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", Ridge(alpha=1.0))
])

# ==========================================
# 5. TRAIN MODEL
# ==========================================

model.fit(X, y)

print("\nModel training completed!")

# ==========================================
# 6. SAVE MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

model_path = "models/ridge_climate_soil_pipeline.joblib"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)

# ==========================================
# 7. SAVE MODEL INFORMATION
# ==========================================

metadata = {
    "model_name": "Ridge Regression",
    "feature_set": "Climate + Soil",
    "target": "yield_mt_per_ha",
    "target_unit": "tonnes per hectare",
    "training_observations": len(df),
    "training_years": sorted(
        int(year) for year in df["year"].unique()
    ),
    "sub_counties": sorted(
        df["sub_county"].unique().tolist()
    ),
    "features": features,
    "ridge_alpha": 1.0,
    "status": "Experimental - not yet operationally validated"
}

with open(
    "models/model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

print("Model metadata saved successfully!")

print("\n===== MODEL SUMMARY =====")
print("Algorithm: Ridge Regression")
print("Features:", len(features))
print("Training records:", len(df))
print("Target: Maize yield (tonnes/ha)")

print("\nFinal model preparation completed!")
