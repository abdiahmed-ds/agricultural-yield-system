
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_complete_agricultural_dataset.csv"
)

# Use only records not flagged for verification
df = df[df["review_status"] == "Normal"].copy()

print("\n===== MODEL COMPARISON DATA =====")
print("Observations:", len(df))
print("Years:", sorted(df["year"].unique()))
print("Sub-counties:", df["sub_county"].nunique())

# ==========================================
# 2. DEFINE TARGET AND GROUPS
# ==========================================

y = df["yield_mt_per_ha"]
groups = df["year"]

# ==========================================
# 3. DEFINE FEATURE GROUPS
# ==========================================

climate_features = [
    "sub_county",
    "year",
    "rainfall_mm",
    "mean_temperature_c",
    "max_temperature_c"
]

soil_features = [
    "soil_ph",
    "organic_carbon_g_kg",
    "clay_percent",
    "sand_percent",
    "total_nitrogen_g_kg"
]

feature_sets = {
    "Climate Only": climate_features,
    "Climate + Soil": climate_features + soil_features
}

# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {
    "Median Baseline": DummyRegressor(strategy="median"),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42
    )
}

# ==========================================
# 5. CROSS-VALIDATION
# ==========================================

logo = LeaveOneGroupOut()

results = []

for feature_name, features in feature_sets.items():

    X = df[features]

    categorical_features = ["sub_county"]

    numerical_features = [
        col for col in features
        if col not in categorical_features
    ]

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

    for model_name, model in models.items():

        fold_mae = []
        fold_rmse = []

        for train_index, test_index in logo.split(
            X, y, groups=groups
        ):

            X_train = X.iloc[train_index]
            X_test = X.iloc[test_index]

            y_train = y.iloc[train_index]
            y_test = y.iloc[test_index]

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = root_mean_squared_error(
                y_test,
                predictions
            )

            fold_mae.append(mae)
            fold_rmse.append(rmse)

        results.append({
            "Feature_Set": feature_name,
            "Model": model_name,
            "Mean_MAE": np.mean(fold_mae),
            "Std_MAE": np.std(fold_mae),
            "Mean_RMSE": np.mean(fold_rmse),
            "Yearly_MAE": np.round(fold_mae, 3).tolist()
        })

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n===== CLIMATE VS SOIL MODEL COMPARISON =====")

print(
    results_df[
        [
            "Feature_Set",
            "Model",
            "Mean_MAE",
            "Std_MAE",
            "Mean_RMSE"
        ]
    ].round(3).to_string(index=False)
)

print("\n===== YEAR-BY-YEAR MAE =====")

for _, row in results_df.iterrows():

    print(
        f"\n{row['Feature_Set']} - {row['Model']}"
    )

    print("Yearly MAE:", row["Yearly_MAE"])

# ==========================================
# 7. SAVE RESULTS
# ==========================================

results_df.to_csv(
    "data/processed/climate_soil_model_comparison.csv",
    index=False
)

print("\nModel comparison completed successfully!")
print("Results saved to:")
print("data/processed/climate_soil_model_comparison.csv")
