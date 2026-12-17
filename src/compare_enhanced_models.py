
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

# ==========================================
# 1. LOAD ENHANCED DATASET
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_enhanced_modeling_dataset.csv"
)

# Keep records marked Normal
df = df[df["review_status"] == "Normal"].copy()

y = df["yield_mt_per_ha"]
groups = df["year"]

# ==========================================
# 2. DEFINE FEATURE SETS
# ==========================================

original_features = [
    "year",
    "rainfall_mm",
    "sub_county"
]

enhanced_features = [
    "year",
    "rainfall_mm",
    "mean_temperature_c",
    "max_temperature_c",
    "sub_county"
]

X_original = df[original_features]
X_enhanced = df[enhanced_features]

# ==========================================
# 3. CREATE VALIDATION STRATEGY
# ==========================================

cv = LeaveOneGroupOut()

# ==========================================
# 4. CREATE MODEL PIPELINE
# ==========================================

def create_random_forest():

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

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=3,
                random_state=42
            )
        )
    ])

# ==========================================
# 5. EVALUATE MODELS
# ==========================================

models = {
    "Median Baseline": (
        DummyRegressor(strategy="median"),
        X_original
    ),

    "Original Random Forest": (
        create_random_forest(),
        X_original
    ),

    "Enhanced Random Forest": (
        create_random_forest(),
        X_enhanced
    )
}

results = []

print("\n===== ENHANCED MODEL COMPARISON =====")

for name, (model, X) in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring="neg_mean_absolute_error"
    )

    mae = -scores

    mean_mae = mae.mean()

    results.append({
        "Model": name,
        "Mean_MAE": mean_mae,
        "Std_MAE": mae.std()
    })

    print(f"\n{name}")
    print("Year-by-year MAE:", mae.round(3))
    print("Mean MAE:", round(mean_mae, 3))
    print("Standard deviation:", round(mae.std(), 3))

# ==========================================
# 6. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/processed/enhanced_model_comparison.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")
print(results_df.round(3).to_string(index=False))

print("\nComparison completed successfully!")

