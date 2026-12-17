import joblib

model = joblib.load(
    "models/ridge_climate_soil_pipeline.joblib"
)

print("\n===== SAVED MODEL INFORMATION =====")

print("Model type:", type(model))

if hasattr(model, "feature_names_in_"):
    print("\nExpected input features:")
    for feature in model.feature_names_in_:
        print("-", feature)

else:
    print("\nInput features are stored inside the pipeline.")

print("\nModel inspection completed!")