
import pandas as pd
import matplotlib

# Use a non-interactive backend
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os


# ==========================================
# 1. LOAD AGRICULTURAL DATA
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_modeling_dataset.csv"
)

# Keep records marked Normal
df = df[df["review_status"] == "Normal"].copy()

print("Dataset loaded successfully!")
print("Total observations:", len(df))


# ==========================================
# 2. CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs("reports/figures", exist_ok=True)


# ==========================================
# 3. PREPARE MAIZE YIELD DATA
# ==========================================

yield_data = df.groupby("sub_county")[
    "yield_mt_per_ha"
].mean().sort_values()

print("\n===== AVERAGE MAIZE YIELD =====")
print(yield_data.round(3))


# ==========================================
# 4. CREATE MAIZE YIELD CHART
# ==========================================

fig, ax = plt.subplots(figsize=(11, 7))

yield_data.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "Average Maize Yield by Sub-County",
    fontsize=16,
    fontweight="bold",
    pad=18
)

ax.set_xlabel(
    "Sub-County",
    fontsize=12
)

ax.set_ylabel(
    "Yield (tonnes per hectare)",
    fontsize=12
)

ax.tick_params(axis="x", rotation=45)

# Add numerical labels above bars
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        padding=5,
        fontsize=11,
        color="black"
    )

# Add space above the highest bar
ax.set_ylim(
    0,
    yield_data.max() * 1.15
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    "reports/figures/subcounty_yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 5. PREPARE RAINFALL DATA
# ==========================================

rainfall_data = df.groupby("sub_county")[
    "rainfall_mm"
].mean().sort_values()

print("\n===== AVERAGE RAINFALL =====")
print(rainfall_data.round(2))


# ==========================================
# 6. CREATE RAINFALL CHART
# ==========================================

fig, ax = plt.subplots(figsize=(11, 7))

rainfall_data.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "Average Annual Rainfall by Sub-County",
    fontsize=16,
    fontweight="bold",
    pad=18
)

ax.set_xlabel(
    "Sub-County",
    fontsize=12
)

ax.set_ylabel(
    "Rainfall (mm)",
    fontsize=12
)

ax.tick_params(axis="x", rotation=45)

# Add numerical labels above bars
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        padding=5,
        fontsize=11,
        color="black"
    )

# Add space above the highest bar
ax.set_ylim(
    0,
    rainfall_data.max() * 1.15
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    "reports/figures/subcounty_rainfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 7. COMPLETION MESSAGE
# ==========================================

print("\n======================================")
print("SUB-COUNTY VISUALIZATION COMPLETED")
print("======================================")

print("\nGenerated files:")

print("1. subcounty_yield.png")
print("2. subcounty_rainfall.png")

print("\nLocation: reports/figures/")
print("\nAll charts saved successfully!")
