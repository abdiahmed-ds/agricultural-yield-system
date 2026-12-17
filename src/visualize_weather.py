
import pandas as pd
import matplotlib.pyplot as plt

# Load annual weather data
df = pd.read_csv(
    "data/processed/garissa_annual_weather.csv"
)

# Create figure
fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 9)
)

# Rainfall visualization
axes[0].plot(
    df["year"],
    df["annual_rainfall_mm"],
    marker="o",
    linewidth=2
)

axes[0].set_title(
    "Annual Rainfall in Garissa (2010-2024)"
)

axes[0].set_xlabel("Year")
axes[0].set_ylabel("Rainfall (mm)")
axes[0].grid(True, alpha=0.3)

# Temperature visualization
axes[1].plot(
    df["year"],
    df["average_temperature_c"],
    marker="o",
    linewidth=2
)

axes[1].set_title(
    "Average Annual Temperature in Garissa"
)

axes[1].set_xlabel("Year")
axes[1].set_ylabel("Temperature (°C)")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

# Save visualization
plt.savefig(
    "reports/figures/weather_trends.png",
    dpi=300
)

plt.show()

print("Weather visualizations saved successfully!")
