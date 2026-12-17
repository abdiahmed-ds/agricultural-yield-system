
import requests
import pandas as pd

# Garissa geographical coordinates
latitude = -0.4536
longitude = 39.6401

# NASA POWER API
url = "https://power.larc.nasa.gov/api/temporal/daily/point"

params = {
    "parameters": "PRECTOTCORR,T2M",
    "community": "AG",
    "longitude": longitude,
    "latitude": latitude,
    "start": "20100101",
    "end": "20241231",
    "format": "JSON"
}

print("Connecting to NASA POWER...")

response = requests.get(
    url,
    params=params,
    timeout=120
)

response.raise_for_status()

data = response.json()

# Extract weather information
weather = data["properties"]["parameter"]

df = pd.DataFrame({
    "date": list(weather["PRECTOTCORR"].keys()),
    "rainfall_mm": list(weather["PRECTOTCORR"].values()),
    "temperature_c": list(weather["T2M"].values())
})

# Convert date
df["date"] = pd.to_datetime(
    df["date"],
    format="%Y%m%d"
)

# Extract year
df["year"] = df["date"].dt.year

# Calculate annual weather summaries
annual_weather = df.groupby("year").agg(
    annual_rainfall_mm=("rainfall_mm", "sum"),
    average_temperature_c=("temperature_c", "mean")
).reset_index()

# Save daily weather
df.to_csv(
    "data/raw/garissa_daily_weather.csv",
    index=False
)

# Save annual weather
annual_weather.to_csv(
    "data/processed/garissa_annual_weather.csv",
    index=False
)

print("\nWeather collection completed!")

print("\nAnnual weather summary:")
print(annual_weather.to_string(index=False))

print("\nDaily records:", len(df))
print("Annual records:", len(annual_weather))
