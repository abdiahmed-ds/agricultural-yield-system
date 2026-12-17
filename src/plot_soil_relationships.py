
import pandas as pd
import matplotlib

# Use a non-interactive backend
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os

# ==========================================
# 1. LOAD SOIL-YIELD ANALYSIS DATA
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_soil_yield_analysis.csv"
)

# ==========================================
# 2. DEFINE SOIL FEATURES
# ==========================================

features = [
    "soil_ph",
    "organic_carbon_g_kg",
    "clay_percent",
    "sand_percent",
    "total_nitrogen_g_kg"
]

# ==========================================
# 3. CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs("reports/figures", exist_ok=True)

# ==========================================
# 4. CREATE SCATTER PLOTS
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 10)
)

axes = axes.flatten()

for i, feature in enumerate(features):

    ax = axes[i]

    ax.scatter(
        df[feature],
        df["median_yield"],
        s=90
    )

    # Add sub-county labels
    for _, row in df.iterrows():

        ax.annotate(
            row["sub_county"],
            (row[feature], row["median_yield"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    # Add a linear trend line for visual guidance
    if df[feature].nunique() > 1:

        ax.plot(
            df[feature],
            df[feature].map(
                lambda x: 0
            ),
            alpha=0
        )

        slope, intercept = __import__("numpy").polyfit(
            df[feature],
            df["median_yield"],
            1
        )

        x_values = __import__("numpy").linspace(
            df[feature].min(),
            df[feature].max(),
            100
        )

        ax.plot(
            x_values,
            slope * x_values + intercept,
            linestyle="--"
        )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel(feature.replace("_", " ").title())
    ax.set_ylabel("Median maize yield (tonnes/ha)")
    ax.grid(alpha=0.3)

# Remove unused sixth subplot
fig.delaxes(axes[5])

fig.suptitle(
    "Soil Characteristics and Median Maize Yield in Garissa County",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "reports/figures/soil_yield_relationships.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Soil relationship charts generated successfully!")
print("Saved: reports/figures/soil_yield_relationships.png")
