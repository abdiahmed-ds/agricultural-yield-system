
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/kenya_maize_yield.csv"
)

# Extract columns
years = df["year"]
yield_values = df["yield_tonnes_per_hectare"]

# Create figure
plt.figure(figsize=(12, 6))

# Plot line chart
plt.plot(
    years,
    yield_values,
    marker="o",
    linewidth=2,
    label="Maize Yield"
)

# Add average yield line
average = yield_values.mean()

plt.axhline(
    average,
    linestyle="--",
    label=f"Average Yield: {average:.2f}"
)

# Labels and title
plt.title(
    "Kenya Maize Yield Trends (2010-2024)"
)

plt.xlabel("Year")
plt.ylabel("Yield (Tonnes per Hectare)")

plt.xticks(years, rotation=45)

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save visualization
plt.savefig(
    "reports/figures/maize_yield_trend.png",
    dpi=300
)

# Display chart
plt.show()

print("Chart saved successfully!")
