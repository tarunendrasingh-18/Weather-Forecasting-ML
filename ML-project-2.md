# Indore Weather Forecast Using Machine Learning

## 1. Abstract

This project implements a multi-target machine-learning system for next-day weather forecasting in Indore, Madhya Pradesh. Historical daily weather observations are used to predict mean temperature, maximum temperature, minimum temperature, rainfall, and maximum wind speed. The prepared dataset contains 4,015 rows and 22 columns after creating lag features and next-day targets. Random Forest and standardized Linear Regression models are compared using a chronological 70:15:15 train-validation-test split. The saved final test results are used to evaluate the selected models. A Streamlit dashboard provides date selection, live Open-Meteo forecast input values, five prediction cards, and test-set MAE/RMSE results.

## 2. Introduction

Weather forecasting supports planning for agriculture, transportation, energy use, and public activity. This project treats forecasting as five supervised regression problems. Historical records for Indore (22.7196°N, 75.8577°E) are obtained from Open-Meteo and stored locally. Each observation uses the current day's five weather variables, the corresponding values from the two preceding days, and the day of year. The application predicts the following day's weather.

## 3. Aim and Objectives

**Aim:** To develop and deploy a machine-learning application that predicts next-day weather parameters for Indore.

**Objectives:**

- Download and inspect historical daily weather data.
- Prepare lag-based and seasonal features.
- Train separate regression models for five targets.
- Compare Random Forest and Linear Regression by chronological validation MAE.
- Evaluate selected models on an untouched final test set.
- Provide predictions through a Streamlit interface using live API values.

## 4. Requirements

### 4.1 Software Requirements

- Python
- pandas for dataset processing
- scikit-learn for regression and evaluation
- Joblib for model serialization
- requests for Open-Meteo API access
- Streamlit for the web interface
- Open-Meteo Archive API and Forecast API

### 4.2 Hardware Requirements

- A computer with enough memory and storage to run Python and store the CSV and model files.
- Internet access is required to download historical or current forecast data.

## 5. Theory

The project uses supervised regression. Linear Regression models a target as a linear combination of input features after StandardScaler standardizes the values. Random Forest Regressor combines multiple decision trees and averages their predictions. Each target has an independent model. MAE measures average absolute prediction error, while RMSE gives higher weight to larger errors:

**MAE = mean(|actual − predicted|)**  
**RMSE = sqrt(mean((actual − predicted)²))**

Lag features represent recent weather conditions. `lag_1` and `lag_2` contain values from the previous two days, and `day_of_year` represents seasonality.

## 6. Methodology

1. Download daily Indore weather data for 1 January 2015 to 31 December 2025.
2. Sort records chronologically and verify missing values.
3. Create lag-1 and lag-2 features for temperature, rainfall, and wind speed variables.
4. Shift the source variables backward to create next-day targets.
5. Remove incomplete rows; retain 4,015 prepared records.
6. Split chronologically: 2,810 training, 602 validation, and 603 test rows.
7. Train two model types for each target and select the model with the lowest validation MAE.
8. Refit the selected models using training plus validation rows and evaluate once on the test period.
9. Save all target models and evaluation metrics, then expose forecasts in Streamlit.

## 7. Implementation: Code and Output

The feature-preparation loop creates lag and seasonal variables:

```python
for column in weather_columns:
    df[f"{column}_lag_1"] = df[column].shift(1)
    df[f"{column}_lag_2"] = df[column].shift(2)
df["day_of_year"] = df["time"].dt.dayofyear
```

The training pipeline compares the two model types and selects using validation MAE:

```python
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=42, min_samples_leaf=2),
    "Linear Regression": make_pipeline(
        StandardScaler(), LinearRegression())
}
best_name = min(validation_results,
                key=lambda name: validation_results[name]["MAE"])
```

The application loads the saved models, obtains the selected date's preceding three days from the forecast API, and displays five metric cards. Rainfall and wind-speed predictions are constrained to zero or greater.

```text
Historical dataset: 4018 rows, 6 columns
Prepared dataset: 4015 rows, 22 columns
Missing values: 0
Saved: models/weather_models.pkl
Saved: models/evaluation_results.pkl
```

**Actual test-set results saved by `train_model.py`:**

| Target | Selected model | Test MAE | Test RMSE |
|---|---|---:|---:|
| Mean temperature | Linear Regression | 0.666 °C | 0.899 °C |
| Maximum temperature | Linear Regression | 0.970 °C | 1.305 °C |
| Minimum temperature | Linear Regression | 0.719 °C | 0.969 °C |
| Rainfall | Random Forest | 2.946 mm | 6.074 mm |
| Maximum wind speed | Random Forest | 2.230 | 2.912 |

## 8. Results and Discussion

Linear Regression was selected for the three temperature targets. Random Forest was selected for rainfall and maximum wind speed. Mean and minimum temperature errors are below 1 °C on the final test set, while maximum temperature MAE is approximately 0.970 °C. Rainfall has the largest error among the five targets, reflecting greater variability and the RMSE of 6.074 mm. Wind-speed units should be interpreted according to the source/API data; the application label displays km/h. Forecast uncertainty is also stated to increase for longer horizons.

## 9. Conclusion

The project successfully converts historical Indore weather records into a next-day multi-target regression application. Chronological validation prevents future data from selecting models, and the final test set provides an unbiased saved evaluation. The Streamlit interface makes the saved models usable with live Open-Meteo inputs.

## 10. Future Scope

- Add weather observations spanning more locations or longer periods.
- Include humidity, pressure, and additional meteorological variables.
- Experiment with boosting, XGBoost, or time-series models.
- Add trend charts and confidence intervals.
- Automate periodic retraining and data-quality checks.
- Add deployment monitoring and forecast-versus-observation comparison.

## 11. References

1. Project source files: `download_data.py`, `prepare_data.py`, `train_model.py`, `predict.py`, and `app.py`.
2. Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
3. Open-Meteo Weather Forecast API: https://open-meteo.com/en/docs
4. scikit-learn documentation: https://scikit-learn.org/stable/
5. Streamlit documentation: https://docs.streamlit.io/
