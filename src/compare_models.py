
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

# Load dataset
df = pd.read_csv(
    "data/processed/garissa_modeling_dataset.csv"
)

# Retain normal records for initial comparison
df = df[df["review_status"] == "Normal"].copy()

# Define input features and target
X = df[["year", "rainfall_mm", "sub_county"]]
y = df["yield_mt_per_ha"]

# Hold out one complete year at a time
groups = df["year"]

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

# Baseline: always predicts the training median
baseline = DummyRegressor(strategy="median")

# Random Forest pipeline
random_forest = Pipeline([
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

# Leave-one-year-out validation
cv = LeaveOneGroupOut()

models = {
    "Median Baseline": baseline,
    "Random Forest": random_forest
}

print("\n===== MODEL COMPARISON =====")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring="neg_mean_absolute_error"
    )

    mae = -scores

    print(f"\n{name}")
    print("Year-by-year MAE:", mae.round(3))
    print("Mean MAE:", round(mae.mean(), 3))

print("\nEvaluation completed.")
