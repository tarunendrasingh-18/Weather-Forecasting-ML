import pandas as pd
import requests
import joblib

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

# Load all trained models
saved_models = joblib.load("models/weather_models.pkl")

latitude = 22.7196
longitude = 75.8577

weather_columns = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

url = "https://api.open-meteo.com/v1/forecast"

params = {
    "latitude": latitude,
    "longitude": longitude,
    "daily": weather_columns,
    "past_days": 3,
    "forecast_days": 1,
    "timezone": "Asia/Kolkata"
}

try:
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()
    daily = pd.DataFrame(data["daily"])
    daily["time"] = pd.to_datetime(daily["time"])

    today = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    # Use today's daily API values as model inputs
    today_rows = daily[daily["time"].dt.date == today]

    if today_rows.empty:
        raise ValueError("Today's weather data is unavailable.")

    current_index = today_rows.index[0]
    current_position = daily.index.get_loc(current_index)

    if current_position < 2:
        raise ValueError("Not enough previous daily records.")

    # Current day and previous two days
    row = {}

    for column in weather_columns:
        for lag in range(3):
            position = current_position - lag
            value = daily.iloc[position][column]

            if pd.isna(value):
                raise ValueError(
                    f"Missing API value for {column}, lag {lag}."
                )

            if lag == 0:
                row[column] = value
            else:
                row[f"{column}_lag_{lag}"] = value

    row["day_of_year"] = today.timetuple().tm_yday

    input_data = pd.DataFrame([row])

    # Generate next-day predictions
    print("\nINDORE WEATHER ML FORECAST")
    print("=" * 35)

    prediction_date = today + timedelta(days=1)

    print("Input date:", today)
    print("Forecast date:", prediction_date)
    print("Note: Today's daily API values may be estimates.")

    output_names = {
        "target_temperature_mean": (
            "Mean temperature", "°C"
        ),
        "target_temperature_max": (
            "Maximum temperature", "°C"
        ),
        "target_temperature_min": (
            "Minimum temperature", "°C"
        ),
        "target_rainfall": (
            "Rainfall", "mm"
        ),
        "target_wind_speed": (
            "Maximum wind speed", "km/h"
        )
    }

    for target, saved in saved_models.items():
        model = saved["model"]
        features = saved["features"]

        prediction = model.predict(input_data[features])[0]

        # Physical weather quantities cannot be negative
        if target in [
            "target_temperature_mean",
            "target_temperature_max",
            "target_temperature_min",
            "target_rainfall",
            "target_wind_speed"
        ]:
            if target in [
                "target_rainfall",
                "target_wind_speed"
            ]:
                prediction = max(0, prediction)

        name, unit = output_names[target]

        print(f"{name}: {prediction:.1f} {unit}")

except (
    requests.RequestException,
    ValueError,
    KeyError,
    IndexError
) as error:
    print("Could not generate predictions:", error)