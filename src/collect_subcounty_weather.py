
import pandas as pd
import requests

# Load representative locations
locations = pd.read_csv(
    "data/processed/garissa_locations.csv"
)

# NASA POWER API settings
base_url = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
)

start_date = "20190101"
end_date = "20231231"

all_weather = []

print("\nCOLLECTING WEATHER DATA FOR GARISSA COUNTY")
print("=" * 50)

for _, location in locations.iterrows():

    sub_county = location["sub_county"]
    place = location["location"]
    latitude = location["latitude"]
    longitude = location["longitude"]

    print(f"\nCollecting data for {sub_county}...")

    parameters = {
        "parameters": "PRECTOTCORR,T2M",
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": start_date,
        "end": end_date,
        "format": "JSON"
    }

    try:
        response = requests.get(
            base_url,
            params=parameters,
            timeout=60
        )

        response.raise_for_status()

        data = response.json()

        weather = data["properties"]["parameter"]

        rainfall = pd.Series(
            weather["PRECTOTCORR"],
            name="rainfall_mm"
        )

        temperature = pd.Series(
            weather["T2M"],
            name="temperature_c"
        )

        df = pd.concat(
            [rainfall, temperature],
            axis=1
        ).reset_index()

        df.rename(
            columns={"index": "date"},
            inplace=True
        )

        df["date"] = pd.to_datetime(
            df["date"],
            format="%Y%m%d"
        )

        df["sub_county"] = sub_county
        df["location"] = place
        df["latitude"] = latitude
        df["longitude"] = longitude

        # Remove NASA POWER missing-value codes
        df.replace(-999, pd.NA, inplace=True)

        all_weather.append(df)

        print(
            f"Successfully collected {len(df)} daily records."
        )

    except Exception as error:

        print(
            f"ERROR collecting {sub_county}: {error}"
        )

# Combine all locations
if all_weather:

    combined = pd.concat(
        all_weather,
        ignore_index=True
    )

    combined.to_csv(
        "data/raw/garissa_subcounty_daily_weather.csv",
        index=False
    )

    print("\n" + "=" * 50)
    print("WEATHER COLLECTION COMPLETED")
    print("Total records:", len(combined))
    print(
        "Sub-counties collected:",
        combined["sub_county"].nunique()
    )

    print(
        "\nSaved to: "
        "data/raw/garissa_subcounty_daily_weather.csv"
    )

else:
    print("\nNo weather data was collected.")
