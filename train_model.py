
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load prepared dataset
df = pd.read_csv("data/prepared_weather.csv")

weather_columns = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

# Create feature list
features = weather_columns.copy()

for column in weather_columns:
    features.append(f"{column}_lag_1")
    features.append(f"{column}_lag_2")

features.append("day_of_year")

target_columns = [
    "target_temperature_mean",
    "target_temperature_max",
    "target_temperature_min",
    "target_rainfall",
    "target_wind_speed"
]

X = df[features]

# Chronological 70:15:15 split
n = len(df)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

os.makedirs("models", exist_ok=True)

all_results = {}
saved_models = {}

for target in target_columns:
    y = df[target]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:validation_end]
    y_test = y.iloc[validation_end:]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2
        ),
        "Linear Regression": make_pipeline(
            StandardScaler(),
            LinearRegression()
        )
    }

    validation_results = {}

    print(f"\n{'=' * 40}")
    print(f"Target: {target}")
    print(f"{'=' * 40}")

    # Compare models using validation data only
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        val_mae = mean_absolute_error(y_val, predictions)
        val_rmse = mean_squared_error(y_val, predictions) ** 0.5

        validation_results[name] = {
            "MAE": val_mae,
            "RMSE": val_rmse
        }

        print(f"\n{name} (Validation)")
        print(f"MAE:  {val_mae:.3f}")
        print(f"RMSE: {val_rmse:.3f}")

    # Choose the model with the lowest validation MAE
    best_name = min(
        validation_results,
        key=lambda name: validation_results[name]["MAE"]
    )

    # Refit the selected model using training + validation data
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])

    best_model = models[best_name]
    best_model.fit(X_train_val, y_train_val)

    # Final evaluation on untouched test data
    test_predictions = best_model.predict(X_test)

    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = mean_squared_error(
        y_test, test_predictions
    ) ** 0.5

    all_results[target] = {
        "selected_model": best_name,
        "validation_results": validation_results,
        "test_MAE": test_mae,
        "test_RMSE": test_rmse
    }

    saved_models[target] = {
        "model": best_model,
        "features": features,
        "model_name": best_name
    }

    print(f"\nSelected model: {best_name}")
    print(f"Final Test MAE:  {test_mae:.3f}")
    print(f"Final Test RMSE: {test_rmse:.3f}")

# Save trained models and evaluation results
joblib.dump(saved_models, "models/weather_models.pkl")
joblib.dump(all_results, "models/evaluation_results.pkl")

print("\nAll models trained and saved!")
print("Models: models/weather_models.pkl")
print("Evaluation: models/evaluation_results.pkl")
