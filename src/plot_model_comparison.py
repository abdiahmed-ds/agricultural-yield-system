
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import os

# ==========================================
# 1. LOAD MODEL COMPARISON RESULTS
# ==========================================

df = pd.read_csv(
    "data/processed/climate_soil_model_comparison.csv"
)

# ==========================================
# 2. PREPARE DATA
# ==========================================

models = [
    "Median Baseline",
    "Ridge Regression",
    "Random Forest"
]

climate = []
soil = []

for model in models:

    climate_value = df[
        (df["Feature_Set"] == "Climate Only") &
        (df["Model"] == model)
    ]["Mean_MAE"].iloc[0]

    soil_value = df[
        (df["Feature_Set"] == "Climate + Soil") &
        (df["Model"] == model)
    ]["Mean_MAE"].iloc[0]

    climate.append(climate_value)
    soil.append(soil_value)

# ==========================================
# 3. CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs("reports/figures", exist_ok=True)

# ==========================================
# 4. CREATE COMPARISON CHART
# ==========================================

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 7))

bars1 = ax.bar(
    x - width / 2,
    climate,
    width,
    label="Climate Only"
)

bars2 = ax.bar(
    x + width / 2,
    soil,
    width,
    label="Climate + Soil"
)

# Add values above bars
ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

# ==========================================
# 5. CHART FORMATTING
# ==========================================

ax.set_title(
    "Climate-Only vs Climate-and-Soil Model Performance",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Machine Learning Model")
ax.set_ylabel("Mean MAE (tonnes per hectare)")

ax.set_xticks(x)
ax.set_xticklabels(models)

ax.legend()

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.set_ylim(
    0,
    max(max(climate), max(soil)) * 1.25
)

plt.tight_layout()

# ==========================================
# 6. SAVE CHART
# ==========================================

plt.savefig(
    "reports/figures/climate_soil_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Model comparison chart generated successfully!")

print(
    "Saved: reports/figures/climate_soil_model_comparison.png"
)
