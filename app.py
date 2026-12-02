import streamlit as st
import pandas as pd
import requests
import joblib

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="Indore Weather Forecast",
    page_icon="🌦️",
    layout="wide"
)


@st.cache_resource
def load_models():
    return joblib.load("models/weather_models.pkl")


st.title("🌦️ Indore Weather Forecast")
st.caption("Machine Learning powered weather predictions")

st.info(
    "Forecasts are estimates. For dates after tomorrow, the model uses "
    "weather API forecast values as inputs, so uncertainty can increase."
)

weather_columns = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

display_names = {
    "target_temperature_mean": ("Mean Temperature", "°C"),
    "target_temperature_max": ("Maximum Temperature", "°C"),
    "target_temperature_min": ("Minimum Temperature", "°C"),
    "target_rainfall": ("Rainfall", "mm"),
    "target_wind_speed": ("Maximum Wind Speed", "km/h")
}

india_tz = ZoneInfo("Asia/Kolkata")
today = datetime.now(india_tz).date()
max_date = today + timedelta(days=7)

selected_date = st.date_input(
    "Select forecast date",
    value=today + timedelta(days=1),
    min_value=today,
    max_value=max_date
)

if st.button("Generate Forecast", type="primary"):
    try:
        models = load_models()
        days_ahead = (selected_date - today).days

        # Fetch weather data for the selected forecast date
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": 22.7196,
                "longitude": 75.8577,
                "daily": weather_columns,
                "past_days": 3,
                "forecast_days": max(1, days_ahead + 1),
                "timezone": "Asia/Kolkata"
            },
            timeout=20
        )

        response.raise_for_status()

        daily = pd.DataFrame(response.json()["daily"])
        daily["time"] = pd.to_datetime(daily["time"]).dt.date
        daily = daily.sort_values("time").reset_index(drop=True)

        # The model predicts the day after its input date
        input_date = selected_date - timedelta(days=1)

        matching_rows = daily.index[
            daily["time"] == input_date
        ].tolist()

        if not matching_rows:
            raise ValueError(
                f"Weather inputs for {input_date} are unavailable."
            )

        input_position = matching_rows[0]

        if input_position < 2:
            raise ValueError("Not enough previous weather records.")

        # Build features using the selected date's preceding three days
        row = {}

        for column in weather_columns:
            for lag in range(3):
                position = input_position - lag
                value = daily.loc[position, column]

                if pd.isna(value):
                    raise ValueError(
                        f"Missing API value for {column} on "
                        f"{daily.loc[position, 'time']}."
                    )

                if lag == 0:
                    row[column] = value
                else:
                    row[f"{column}_lag_{lag}"] = value

        row["day_of_year"] = input_date.timetuple().tm_yday

        input_data = pd.DataFrame([row])

        st.subheader(f"Forecast for {selected_date:%d %B %Y}")

        if days_ahead == 0:
            st.caption(
                "Today's forecast uses recent daily weather data."
            )
        elif days_ahead == 1:
            st.caption(
                "Tomorrow's prediction uses today's API weather data."
            )
        else:
            st.caption(
                "This prediction uses API forecast values from preceding "
                "days. Uncertainty may increase with the forecast horizon."
            )

        # Generate predictions
        results = {}

        for target, saved in models.items():
            prediction = float(
                saved["model"].predict(
                    input_data[saved["features"]]
                )[0]
            )

            if target in (
                "target_rainfall",
                "target_wind_speed"
            ):
                prediction = max(0.0, prediction)

            results[target] = prediction

        # Display forecast cards
        cards = st.columns(5)

        for card, (target, (label, unit)) in zip(
            cards, display_names.items()
        ):
            with card:
                st.metric(
                    label=label,
                    value=f"{results[target]:.1f} {unit}"
                )

        # Display model evaluation
        st.divider()
        st.subheader("Model Evaluation: Final Test Set")

        try:
            evaluation = joblib.load(
                "models/evaluation_results.pkl"
            )

            eval_rows = []

            for target, result in evaluation.items():
                label, _ = display_names[target]

                eval_rows.append({
                    "Weather Parameter": label,
                    "Selected Model": result["selected_model"],
                    "Test MAE": round(result["test_MAE"], 3),
                    "Test RMSE": round(result["test_RMSE"], 3)
                })

            st.dataframe(
                pd.DataFrame(eval_rows),
                use_container_width=True,
                hide_index=True
            )

        except (FileNotFoundError, KeyError):
            st.warning(
                "Evaluation results unavailable. "
                "Run train_model.py first."
            )

        st.caption(
            "MAE and RMSE describe historical test-set errors; "
            "they do not guarantee this forecast's accuracy."
        )

    except requests.RequestException as error:
        st.error(f"Weather API error: {error}")

    except (
        FileNotFoundError,
        KeyError,
        ValueError,
        IndexError
    ) as error:
        st.error(f"Could not generate forecast: {error}")

st.divider()
st.caption(
    "Data source: Open-Meteo | Location: Indore, Madhya Pradesh"
)