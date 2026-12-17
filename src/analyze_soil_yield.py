
import pandas as pd

# ==========================================
# 1. LOAD THE INTEGRATED DATASET
# ==========================================

df = pd.read_csv(
    "data/processed/garissa_complete_agricultural_dataset.csv"
)

# ==========================================
# 2. CALCULATE MEDIAN YIELD PER SUB-COUNTY
# ==========================================

yield_by_subcounty = (
    df.groupby("sub_county")["yield_mt_per_ha"]
    .median()
    .reset_index()
)

yield_by_subcounty.rename(
    columns={"yield_mt_per_ha": "median_yield"},
    inplace=True
)

# ==========================================
# 3. GET ONE SOIL RECORD PER SUB-COUNTY
# ==========================================

soil_columns = [
    "sub_county",
    "soil_ph",
    "organic_carbon_g_kg",
    "clay_percent",
    "sand_percent",
    "total_nitrogen_g_kg"
]

soil = df[soil_columns].drop_duplicates(
    subset="sub_county"
)

# ==========================================
# 4. MERGE SOIL AND MEDIAN YIELD
# ==========================================

analysis = pd.merge(
    yield_by_subcounty,
    soil,
    on="sub_county",
    how="inner",
    validate="one_to_one"
)

analysis = analysis.sort_values("sub_county")

print("\n===== SOIL AND MAIZE YIELD DATA =====")

print(analysis.round(3).to_string(index=False))

print("\nNumber of sub-counties:", len(analysis))

# ==========================================
# 5. CALCULATE PEARSON CORRELATION
# ==========================================

soil_features = [
    "soil_ph",
    "organic_carbon_g_kg",
    "clay_percent",
    "sand_percent",
    "total_nitrogen_g_kg"
]

print("\n===== PEARSON CORRELATION WITH MEDIAN YIELD =====")

pearson = analysis[
    soil_features + ["median_yield"]
].corr(method="pearson")["median_yield"].drop("median_yield")

print(pearson.sort_values(ascending=False).round(3))

# ==========================================
# 6. CALCULATE SPEARMAN CORRELATION
# ==========================================

print("\n===== SPEARMAN CORRELATION WITH MEDIAN YIELD =====")

spearman = analysis[
    soil_features + ["median_yield"]
].corr(method="spearman")["median_yield"].drop("median_yield")

print(spearman.sort_values(ascending=False).round(3))

# ==========================================
# 7. SAVE ANALYSIS DATA
# ==========================================

analysis.to_csv(
    "data/processed/garissa_soil_yield_analysis.csv",
    index=False
)

print("\nSoil-yield analysis dataset saved successfully!")

print("\nAnalysis completed successfully!")
