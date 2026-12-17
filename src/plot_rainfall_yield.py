
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "data/processed/garissa_agricultural_weather.csv"
)

# Separate observations
normal = df[df["review_status"] == "Normal"]
flagged = df[
    df["review_status"] == "Requires verification"
]

# Create scatter plot
plt.figure(figsize=(10, 6))

plt.scatter(
    normal["rainfall_mm"],
    normal["yield_mt_per_ha"],
    label="Normal observations",
    alpha=0.7
)

plt.scatter(
    flagged["rainfall_mm"],
    flagged["yield_mt_per_ha"],
    label="Requires verification",
    marker="X",
    s=100
)

plt.xlabel("Annual Rainfall (mm)")
plt.ylabel("Maize Yield (MT/ha)")
plt.title("Rainfall vs Maize Yield - Garissa County")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "reports/figures/rainfall_vs_yield.png",
    dpi=300
)

plt.show()

print("Scatter plot saved successfully!")
