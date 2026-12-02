
import requests
import pandas as pd
from pathlib import Path

# Folder to store the dataset
Path("data").mkdir(exist_ok=True)

# Location: Indore, Madhya Pradesh
url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": 22.7196,
    "longitude": 75.8577,
    "start_date": "2015-01-01",
    "end_date": "2025-12-31",
    "daily": [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "wind_speed_10m_max"
    ],
    "timezone": "Asia/Kolkata"
}

print("Downloading weather data...")

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

data = response.json()

df = pd.DataFrame(data["daily"])

df.to_csv("data/indore_weather.csv", index=False)

print("\nDownload successful!")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())
