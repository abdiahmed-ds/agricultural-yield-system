import streamlit as st
import pandas as pd
import joblib
import textwrap
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AgroInsight KE | Agricultural Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed" / "garissa_complete_agricultural_dataset.csv"
MODEL_FILE = BASE_DIR / "models" / "ridge_climate_soil_pipeline.joblib"

# ============================================================
# 2. PROFESSIONAL THEME
# ============================================================

st.markdown(textwrap.dedent("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --forest: #123B2A;
    --forest2: #1D563A;
    --leaf: #79A84A;
    --cream: #F3F5EC;
    --ink: #20372A;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #F3F5EC 0%, #EAF0E4 58%, #F5F0E7 100%);
    color: var(--ink);
}

.block-container {
    max-width: 1500px;
    padding-top: 1.4rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #103725 0%, #1D563A 70%, #315F40 100%);
}

section[data-testid="stSidebar"] * {
    color: #F7FAF3 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-weight: 600;
}

.hero {
    min-height: 310px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 42px 48px;
    border-radius: 25px;
    color: white;
    background:
        linear-gradient(90deg, rgba(9,39,25,.96), rgba(16,64,38,.78), rgba(20,60,34,.28)),
        url("https://images.unsplash.com/photo-1500382017468-9049fed747ef?w=1800&auto=format&fit=crop");
    background-size: cover;
    background-position: center;
    box-shadow: 0 18px 40px rgba(26,65,39,.15);
    margin-bottom: 28px;
}

.hero-tag {
    display: inline-block;
    width: fit-content;
    padding: 8px 14px;
    border: 1px solid rgba(220,236,199,.45);
    border-radius: 30px;
    background: rgba(196,217,155,.18);
    color: #EAF5D9;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
}

.hero h1 {
    color: white;
    font-family: 'Playfair Display', serif;
    font-size: clamp(30px, 4vw, 48px);
    line-height: 1.12;
    margin: 20px 0 12px;
}

.hero p {
    max-width: 780px;
    color: #E3EDDF;
    font-size: 15px;
    line-height: 1.8;
}

.section-title {
    color: #19452E;
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    font-weight: 700;
    margin: 27px 0 5px;
}

.section-subtitle {
    color: #718071;
    font-size: 13px;
    margin-bottom: 18px;
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,.97);
    border: 1px solid #DFE8D8;
    border-radius: 17px;
    padding: 18px 20px;
    box-shadow: 0 8px 22px rgba(38,68,43,.055);
}

div[data-testid="stMetricLabel"] {
    color: #6D7E6B;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #19452E;
    font-weight: 800;
}

.panel {
    background: rgba(255,255,255,.97);
    border: 1px solid #DFE8D8;
    border-radius: 18px;
    padding: 19px 21px;
    box-shadow: 0 8px 22px rgba(38,68,43,.05);
    margin-bottom: 8px;
}

.panel h3 {
    color: #19452E;
    margin: 0 0 5px 0;
    font-size: 17px;
}

.small-note {
    color: #718071;
    font-size: 12px;
    line-height: 1.6;
}

.photo-caption {
    background: #173F2C;
    color: #F3F7EF;
    padding: 10px 12px;
    border-radius: 0 0 12px 12px;
    font-size: 12px;
    text-align: center;
}

div[data-testid="stImage"] img { border-radius: 15px; object-fit: cover; }


/* ALIGNED AGRICULTURAL PHOTO GALLERY */
div[data-testid="stImage"] img {
    width: 100%;
    height: 230px;
    object-fit: cover;
    border-radius: 15px;
}

.gallery-card {
    min-height: 175px;
    background: #FFFFFF;
    border: 1px solid #DFE8D8;
    border-radius: 0 0 15px 15px;
    padding: 18px 20px;
    min-height: 132px;
    margin-top: -8px;
    box-shadow: 0 8px 22px rgba(38,68,43,.05);
}

.gallery-card h3 {
    color: #19452E;
    font-size: 17px;
    margin: 0 0 8px 0;
}

.gallery-card p {
    color: #718071;
    font-size: 13px;
    line-height: 1.65;
    margin: 0;
}


/* PROFESSIONAL AGRICULTURAL PHOTO GALLERY */
div[data-testid="stImage"] img {
    width: 100%;
    height: 230px;
    object-fit: cover;
    border-radius: 15px;
}

.gallery-card {
    background: #FFFFFF;
    border: 1px solid #DFE8D8;
    border-radius: 0 0 15px 15px;
    padding: 18px 20px;
    min-height: 132px;
    margin-top: -8px;
    box-shadow: 0 8px 22px rgba(38,68,43,.05);
}

.gallery-card h3 {
    color: #19452E;
    font-size: 17px;
    margin: 0 0 8px 0;
}

.gallery-card p {
    color: #718071;
    font-size: 13px;
    line-height: 1.65;
    margin: 0;
}

.result-card {
    background: linear-gradient(135deg, #123B2A, #39734A);
    color: white;
    border-radius: 20px;
    padding: 28px;
    text-align: center;
    box-shadow: 0 12px 28px rgba(25,65,39,.16);
}

.result-card h2 {
    color: #D6E9BC;
    font-size: 14px;
    letter-spacing: 1px;
}

.result-card h1 {
    color: white;
    font-size: 42px;
    margin: 8px 0;
}

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(135deg, #1D563A, #79A84A);
    color: white;
    border: 0;
    border-radius: 11px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover, .stFormSubmitButton > button:hover {
    background: #123B2A;
    color: white;
    border: 0;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 10px;
}

.footer {
    margin-top: 42px;
    padding: 23px;
    border-radius: 16px;
    text-align: center;
    color: #DDEBDD;
    background: #123B2A;
}

.footer strong {
    color: #C4D99B;
}

hr {
    border-color: #DCE6D6;
}
</style>
"""), unsafe_allow_html=True)

# ============================================================
# 3. LOAD DATA AND MODEL
# ============================================================

@st.cache_data
def load_data(path):
    data = pd.read_csv(path)
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    return data

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not DATA_FILE.exists():
    st.error(
        "Agricultural dataset not found. Expected file: "
        "data/processed/garissa_complete_agricultural_dataset.csv"
    )
    st.stop()

df = load_data(str(DATA_FILE))

required_columns = [
    "sub_county", "year", "rainfall_mm",
    "mean_temperature_c", "max_temperature_c",
    "yield_mt_per_ha", "review_status", "soil_ph",
    "organic_carbon_g_kg", "clay_percent",
    "sand_percent", "total_nitrogen_g_kg"
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error("Missing dataset columns: " + ", ".join(missing_columns))
    st.stop()

# Keep the original dataset intact. Use only records marked Normal
# for the dashboard's analytical charts.
clean_df = df[
    df["review_status"].astype(str).str.lower().eq("normal")
].copy()

if clean_df.empty:
    st.error("No observations marked Normal were found in the dataset.")
    st.stop()

# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(textwrap.dedent("""
    <div style="text-align:center; padding:22px 5px;">
        <div style="font-size:50px;">🌿</div>
        <h2 style="color:white; margin:4px 0;">AGROINSIGHT KE</h2>
        <p style="color:#D4E5CF; font-size:11px; letter-spacing:1.5px;">
            AGRICULTURAL INTELLIGENCE
        </p>
    </div>
    """), unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Yield Prediction", "About Project"]
    )

    st.divider()

    st.markdown(textwrap.dedent("""
    <div style="background:rgba(255,255,255,.11); padding:16px; border-radius:13px;">
        <div style="font-size:10px; letter-spacing:1px; color:#D5E7D0;">
            STUDY AREA
        </div>
        <h3 style="color:white; margin:8px 0 3px;">Garissa County</h3>
        <div style="font-size:12px; color:#D5E7D0;">Kenya · East Africa</div>
    </div>
    """), unsafe_allow_html=True)

    st.write("")
    st.caption("Research prototype · 2019–2023")

# ============================================================
# 5. HERO BANNER
# ============================================================

st.markdown(textwrap.dedent("""
<div class="hero">
    <span class="hero-tag">🌱 SMART AGRICULTURE · KENYA</span>
    <h1>Growing a Smarter Agricultural Future</h1>
    <p>
        Explore maize productivity, rainfall patterns, temperature
        conditions and soil characteristics across Garissa County
        using environmental data and experimental machine learning.
    </p>
</div>
"""), unsafe_allow_html=True)

# ============================================================
# 6. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">Agricultural Intelligence Overview</div>'
        '<div class="section-subtitle">Explore maize productivity and environmental conditions across Garissa County.</div>',
        unsafe_allow_html=True
    )

    # Interactive filters
    filter1, filter2 = st.columns(2)

    available_years = sorted(
        clean_df["year"].dropna().astype(int).unique().tolist()
    )
    available_places = sorted(
        clean_df["sub_county"].dropna().unique().tolist()
    )

    with filter1:
        selected_years = st.multiselect(
            "Filter by year",
            available_years,
            default=available_years
        )

    with filter2:
        selected_places = st.multiselect(
            "Filter by sub-county",
            available_places,
            default=available_places
        )

    view = clean_df[
        clean_df["year"].isin(selected_years)
        & clean_df["sub_county"].isin(selected_places)
    ].copy()

    if view.empty:
        st.info("Select at least one year and one sub-county to display the dashboard.")
        st.stop()

    # KPI cards
    st.markdown(
        '<div class="section-title">Key Agricultural Indicators</div>',
        unsafe_allow_html=True
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Average maize yield",
        f"{view['yield_mt_per_ha'].mean():.2f} t/ha"
    )

    k2.metric(
        "Average annual rainfall",
        f"{view['rainfall_mm'].mean():,.0f} mm"
    )

    k3.metric(
        "Sub-counties analysed",
        str(view["sub_county"].nunique())
    )

    k4.metric(
        "Records analysed",
        str(len(view))
    )

    # Rainfall and yield time series
    st.markdown(
        '<div class="section-title">Climate and Productivity Trends</div>'
        '<div class="section-subtitle">Historical patterns using records marked Normal. Records flagged for verification are excluded from these charts.</div>',
        unsafe_allow_html=True
    )

    chart1, chart2 = st.columns(2)

    with chart1:
        st.markdown(textwrap.dedent("""
        <div class="panel">
            <h3>🌧️ Annual Rainfall Trend</h3>
            <div class="small-note">Average annual CHIRPS rainfall across selected sub-counties.</div>
        </div>
        """), unsafe_allow_html=True)

        rainfall_trend = (
            view.groupby("year")["rainfall_mm"]
            .mean()
            .sort_index()
        )

        st.line_chart(
            rainfall_trend,
            y_label="Rainfall (mm)",
            x_label="Year",
            use_container_width=True
        )

    with chart2:
        st.markdown(textwrap.dedent("""
        <div class="panel">
            <h3>🌽 Maize Yield Trend</h3>
            <div class="small-note">Average recorded maize yield across selected locations.</div>
        </div>
        """), unsafe_allow_html=True)

        yield_trend = (
            view.groupby("year")["yield_mt_per_ha"]
            .mean()
            .sort_index()
        )

        st.line_chart(
            yield_trend,
            y_label="Yield (tonnes/ha)",
            x_label="Year",
            use_container_width=True
        )

    # Sub-county comparison
    st.markdown(
        '<div class="section-title">Sub-County Performance</div>'
        '<div class="section-subtitle">Compare yield and temperature patterns between selected locations.</div>',
        unsafe_allow_html=True
    )

    chart3, chart4 = st.columns(2)

    with chart3:
        st.markdown(textwrap.dedent("""
        <div class="panel">
            <h3>📊 Median Maize Yield by Sub-County</h3>
            <div class="small-note">Median yield reduces the influence of unusually high observations.</div>
        </div>
        """), unsafe_allow_html=True)

        median_yield = (
            view.groupby("sub_county")["yield_mt_per_ha"]
            .median()
            .sort_values(ascending=False)
        )

        st.bar_chart(
            median_yield,
            y_label="Median yield (tonnes/ha)",
            x_label="Sub-county",
            use_container_width=True
        )

    with chart4:
        st.markdown(textwrap.dedent("""
        <div class="panel">
            <h3>🌡️ Mean Temperature by Sub-County</h3>
            <div class="small-note">Average annual mean temperature in the selected records.</div>
        </div>
        """), unsafe_allow_html=True)

        temperature_profile = (
            view.groupby("sub_county")["mean_temperature_c"]
            .mean()
            .sort_values(ascending=False)
        )

        st.bar_chart(
            temperature_profile,
            y_label="Temperature (°C)",
            x_label="Sub-county",
            use_container_width=True
        )

    # Rainfall versus yield relationship
    st.markdown(
        '<div class="section-title">Rainfall and Maize Productivity</div>',
        unsafe_allow_html=True
    )

    scatter_data = view[["rainfall_mm", "yield_mt_per_ha"]].dropna()
    if len(scatter_data) > 1:
        st.scatter_chart(
            view,
            x="rainfall_mm",
            y="yield_mt_per_ha",
            color="sub_county",
            x_label="Annual rainfall (mm)",
            y_label="Maize yield (tonnes/ha)",
            use_container_width=True
        )
    else:
        st.info("More records are needed to display the rainfall-yield relationship.")

    st.caption(
        "This chart shows association, not proof that rainfall alone causes changes in maize yield."
    )

    # Soil property analysis
    st.markdown(
        '<div class="section-title">Soil Characteristics Explorer</div>'
        '<div class="section-subtitle">Explore modelled soil properties at representative sub-county locations.</div>',
        unsafe_allow_html=True
    )

    soil_fields = [
        "soil_ph",
        "organic_carbon_g_kg",
        "clay_percent",
        "sand_percent",
        "total_nitrogen_g_kg"
    ]

    soil_labels = {
        "soil_ph": "Soil pH",
        "organic_carbon_g_kg": "Organic carbon (g/kg)",
        "clay_percent": "Clay (%)",
        "sand_percent": "Sand (%)",
        "total_nitrogen_g_kg": "Total nitrogen (g/kg)"
    }

    selected_soil = st.selectbox(
        "Choose a soil property",
        soil_fields,
        format_func=lambda col: soil_labels[col]
    )

    soil_profile = (
        view.groupby("sub_county")[selected_soil]
        .first()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        soil_profile,
        y_label=soil_labels[selected_soil],
        x_label="Sub-county",
        use_container_width=True
    )

    st.caption(
        "SoilGrids estimates are sampled at representative locations. "
        "They are not laboratory measurements or sub-county-wide averages."
    )

    # ========================================================
    # AGRICULTURAL IMPACT GALLERY
    # Photographs supplied by the project owner
    # ========================================================

    st.markdown(
        '<div class="section-title">How AgroInsight KE Supports Agriculture</div>'
        '<div class="section-subtitle">Real agricultural activities that the platform aims to support across farming communities.</div>',
        unsafe_allow_html=True
    )

    gallery_items = [
        {
            "title": "Agricultural Advisory",
            "description": "Agricultural officers and farmers can discuss crop conditions, share practical knowledge and use local information to guide farm decisions.",
            "filename": "agricultural_advisory.jpg"
        },
        {
            "title": "Community Engagement",
            "description": "Field demonstrations and farmer gatherings can help communities understand agricultural practices and exchange experience.",
            "filename": "community_field_day.jpg"
        },
        {
            "title": "Harvest and Food Security",
            "description": "Understanding crop performance can support local discussions about harvests, production challenges and food-security planning.",
            "filename": "harvest_food_security.jpg"
        }
    ]

    gallery_columns = st.columns(3, gap="large")

    for column, item in zip(gallery_columns, gallery_items):
        with column:
            local_image = BASE_DIR / "assets" / item["filename"]
            if local_image.exists():
                st.image(str(local_image), use_container_width=True)
            else:
                st.warning(f"Gallery photograph not found: {item['filename']}")

            st.markdown(
                textwrap.dedent(f"""
                <div class="gallery-card">
                    <h3>{item["title"]}</h3>
                    <p>{item["description"]}</p>
                </div>
                """),
                unsafe_allow_html=True
            )

    # Historical records table
    st.markdown(
        '<div class="section-title">Historical Agricultural Records</div>',
        unsafe_allow_html=True
    )

    display_columns = [
        "sub_county",
        "year",
        "rainfall_mm",
        "mean_temperature_c",
        "max_temperature_c",
        "yield_mt_per_ha"
    ]

    st.dataframe(
        view[display_columns].sort_values(["year", "sub_county"]),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download filtered data (CSV)",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="agroinsight_filtered_data.csv",
        mime="text/csv"
    )

# ============================================================
# 7. YIELD PREDICTION PAGE
# ============================================================

elif page == "Yield Prediction":

    st.markdown(
        '<div class="section-title">🌾 Maize Yield Prediction</div>'
        '<div class="section-subtitle">Enter environmental conditions to generate an experimental model estimate.</div>',
        unsafe_allow_html=True
    )

    if not MODEL_FILE.exists():
        st.error(
            "Model file not found: models/ridge_climate_soil_pipeline.joblib"
        )
        st.stop()

    try:
        model = load_model(str(MODEL_FILE))
    except Exception as error:
        st.error("The saved prediction model could not be loaded.")
        st.code(str(error))
        st.stop()

    soil_columns = [
        "soil_ph",
        "organic_carbon_g_kg",
        "clay_percent",
        "sand_percent",
        "total_nitrogen_g_kg"
    ]

    soil_defaults = df.groupby("sub_county")[soil_columns].first()
    sub_counties = sorted(df["sub_county"].dropna().unique().tolist())

    st.markdown(textwrap.dedent("""
    <div class="panel">
        <h3>How prediction works</h3>
        <div class="small-note">
            Select a sub-county, enter climate conditions and review the
            representative soil estimates. The saved Ridge Regression
            pipeline will estimate maize yield from these inputs.
        </div>
    </div>
    """), unsafe_allow_html=True)

    with st.form("prediction_form"):

        st.markdown("### 📍 Location and Climate")

        col1, col2 = st.columns(2)

        with col1:
            selected_place = st.selectbox(
                "Select sub-county",
                sub_counties
            )

            prediction_year = st.number_input(
                "Prediction year",
                min_value=2019,
                max_value=2100,
                value=2024,
                step=1
            )

            rainfall = st.number_input(
                "Annual rainfall (mm)",
                min_value=0.0,
                max_value=3000.0,
                value=500.0,
                step=10.0
            )

        with col2:
            mean_temperature = st.number_input(
                "Mean temperature (°C)",
                min_value=0.0,
                max_value=50.0,
                value=28.0,
                step=0.1
            )

            maximum_temperature = st.number_input(
                "Maximum temperature (°C)",
                min_value=0.0,
                max_value=60.0,
                value=33.0,
                step=0.1
            )

        st.markdown("### 🟤 Soil Characteristics")

        st.caption(
            "Default soil values are representative SoilGrids estimates "
            "for the selected sub-county. Change them only when you have "
            "better local measurements."
        )

        defaults = soil_defaults.loc[selected_place]

        soil1, soil2, soil3 = st.columns(3)

        with soil1:
            soil_ph = st.number_input(
                "Soil pH",
                min_value=0.0,
                max_value=14.0,
                value=float(defaults["soil_ph"]),
                step=0.1
            )

            organic_carbon = st.number_input(
                "Organic carbon (g/kg)",
                min_value=0.0,
                value=float(defaults["organic_carbon_g_kg"]),
                step=0.1
            )

        with soil2:
            clay = st.number_input(
                "Clay (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["clay_percent"]),
                step=0.1
            )

            sand = st.number_input(
                "Sand (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["sand_percent"]),
                step=0.1
            )

        with soil3:
            nitrogen = st.number_input(
                "Total nitrogen (g/kg)",
                min_value=0.0,
                value=float(defaults["total_nitrogen_g_kg"]),
                step=0.1
            )

        submitted = st.form_submit_button(
            "🌱 Generate Yield Estimate",
            use_container_width=True
        )

    if submitted:

        if mean_temperature > maximum_temperature:
            st.error(
                "Maximum temperature should not be lower than mean temperature."
            )

        elif clay + sand > 100:
            st.error(
                "Clay and sand percentages add up to more than 100%. "
                "Please review the soil inputs."
            )

        else:
            input_data = pd.DataFrame([{
                "sub_county": selected_place,
                "year": int(prediction_year),
                "rainfall_mm": rainfall,
                "mean_temperature_c": mean_temperature,
                "max_temperature_c": maximum_temperature,
                "soil_ph": soil_ph,
                "organic_carbon_g_kg": organic_carbon,
                "clay_percent": clay,
                "sand_percent": sand,
                "total_nitrogen_g_kg": nitrogen
            }])

            prediction = float(model.predict(input_data)[0])

            st.markdown("---")
            st.markdown("### Prediction Result")

            if prediction < 0:
                st.error(
                    f"The model returned {prediction:.2f} tonnes/ha. "
                    "A negative yield is not physically meaningful. "
                    "Do not interpret this as a valid forecast."
                )
            else:
                st.markdown(textwrap.dedent(f"""
                <div class="result-card">
                    <h2>EXPERIMENTAL ESTIMATED MAIZE YIELD</h2>
                    <h1>{prediction:.2f} tonnes/ha</h1>
                    <p>📍 {selected_place} · {int(prediction_year)}</p>
                </div>
                """), unsafe_allow_html=True)

            st.markdown("### Input Conditions")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            if int(prediction_year) > int(df["year"].max()):
                st.warning(
                    "This year is beyond the model's historical training "
                    "period (2019–2023). The result is an extrapolation "
                    "and may be unreliable."
                )

            st.warning(
                "Research limitation: the model was trained on only "
                "33 records marked Normal. Year-based validation showed "
                "that the median baseline performed better. Treat this "
                "as an experimental estimate, not a guaranteed harvest forecast."
            )

# ============================================================
# 8. ABOUT PROJECT PAGE
# ============================================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">🌍 About AgroInsight KE</div>',
        unsafe_allow_html=True
    )

    st.markdown(textwrap.dedent("""
    <div class="panel">
        <h3>Project Overview</h3>
        <p>
            AgroInsight KE is an agricultural data science research
            prototype investigating maize productivity and environmental
            conditions across seven sub-counties in Garissa County, Kenya.
        </p>

        <h3>Research Objectives</h3>
        <ul>
            <li>Analyse historical maize production and yield records.</li>
            <li>Explore rainfall and temperature patterns.</li>
            <li>Examine selected soil characteristics.</li>
            <li>Develop and evaluate experimental machine-learning models.</li>
            <li>Present findings through an interactive dashboard.</li>
        </ul>

        <h3>Data Sources</h3>
        <ul>
            <li>Garissa County Statistical Abstract 2024 — maize area and production records.</li>
            <li>CHIRPS — gridded rainfall estimates.</li>
            <li>NASA POWER — gridded weather estimates.</li>
            <li>ISRIC SoilGrids — modelled soil-property estimates.</li>
        </ul>
    </div>
    """), unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Research Limitations</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "The dataset contains 35 sub-county/year records, including "
        "two yield observations flagged for verification. Dashboard "
        "charts exclude those flagged records. Weather and soil values "
        "are gridded estimates sampled at representative locations, "
        "not direct measurements across entire sub-counties."
    )

    st.info(
        "The current model is experimental and has not demonstrated "
        "better predictive performance than a simple median baseline "
        "in year-based validation."
    )

# ============================================================
# 9. FOOTER
# ============================================================

st.markdown(textwrap.dedent("""
<div class="footer">
    <strong>🌿 AGROINSIGHT KE</strong>
    <div style="margin-top:6px;">
        Smart Agriculture · Environmental Intelligence · Data Science
    </div>
    <div style="font-size:11px; margin-top:7px;">
        Garissa County, Kenya · Research Prototype
    </div>
</div>
"""), unsafe_allow_html=True)
