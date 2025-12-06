import os
import requests
import pandas as pd
import pyarrow as pa


#  Configure NYC location and date range for 2023

LAT, LON = 40.7128, -74.0060  # New York City
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

# We request hourly temperature, humidity, pressure, wind speed
url = (
    "https://archive-api.open-meteo.com/v1/archive"
    f"?latitude={LAT}&longitude={LON}"
    f"&start_date={START_DATE}&end_date={END_DATE}"
    "&hourly=temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m"
    "&timezone=America%2FNew_York"
)

print(" Requesting full-year 2023 weather data from Open-Meteo")
print(f"URL:\n{url}\n")

response = requests.get(url, timeout=60)
print(f"HTTP status: {response.status_code}")

if response.status_code != 200:
    raise Exception(f" Weather API request failed: {response.text}")

data = response.json()

if "hourly" not in data:
    raise KeyError(" 'hourly' key missing from API response.")

hourly = data["hourly"]


# Build DataFrame

df = pd.DataFrame({
    "datetime": pd.to_datetime(hourly["time"]),
    "temp": hourly["temperature_2m"],
    "humidity": hourly["relative_humidity_2m"],
    "pressure": hourly["pressure_msl"],
    "wind_speed": hourly["wind_speed_10m"],
})

df["hour"] = df["datetime"].dt.hour
df["month"] = df["datetime"].dt.month

print(f" Retrieved {len(df)} hourly records "
      f"from {df['datetime'].min()} to {df['datetime'].max()}")


#  Save raw JSON and processed Parquet

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

raw_json_path = "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/Term Project/Term Project Code/data/raw/weather_openmeteo_2023.json"
parquet_path = "/Users/tanmayharwani/Documents/CS 777 Big Data Analytics/Term Project/Term Project Code/data/processed/weather_data_2023_fullyear.parquet"

with open(raw_json_path, "w") as f:
    f.write(response.text)

df.to_parquet(parquet_path, index=False, engine="pyarrow", coerce_timestamps="ms")

print(" Full-year weather data saved to:")
print(f"   • {raw_json_path}")
print(f"   • {parquet_path}")

print("\n Sample data preview:")
print(df.head())