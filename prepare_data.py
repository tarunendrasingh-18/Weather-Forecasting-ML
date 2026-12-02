import pandas as pd

# Load existing historical data
df = pd.read_csv("data/indore_weather.csv")

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

weather_columns = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

# Previous two days' weather
for column in weather_columns:
    df[f"{column}_lag_1"] = df[column].shift(1)
    df[f"{column}_lag_2"] = df[column].shift(2)

# Seasonal information
df["day_of_year"] = df["time"].dt.dayofyear

# Predict the next day's weather
target_columns = {
    "target_temperature_mean": "temperature_2m_mean",
    "target_temperature_max": "temperature_2m_max",
    "target_temperature_min": "temperature_2m_min",
    "target_rainfall": "precipitation_sum",
    "target_wind_speed": "wind_speed_10m_max"
}

for target, source in target_columns.items():
    df[target] = df[source].shift(-1)

# Remove rows without enough historical data or next-day targets
df = df.dropna().reset_index(drop=True)

# Save prepared dataset
df.to_csv("data/prepared_weather.csv", index=False)

print("Data preparation completed!")
print("Total records:", len(df))

print("\nSample targets:")
print(df[[
    "time",
    "target_temperature_mean",
    "target_temperature_max",
    "target_temperature_min",
    "target_rainfall",
    "target_wind_speed"
]].head())

print("\nMissing values:", df.isnull().sum().sum())
print("\nPrepared dataset saved successfully!")