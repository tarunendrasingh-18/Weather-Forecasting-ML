
# 🌦️ Weather Forecasting ML System

A Machine Learning-based Weather Forecasting System that predicts next-day weather conditions for Indore, Madhya Pradesh, India using historical weather data.

The project implements and compares **Random Forest Regression** and **Linear Regression** models to forecast important weather parameters.

## 📌 Project Overview

Weather forecasting plays an important role in daily planning and decision-making. This project uses historical weather data to train machine learning models and generate next-day weather predictions.

The system uses historical weather records from 2015 to 2025 and provides predictions through an interactive Streamlit web application.

## ✨ Features

- Next-day weather forecasting for Indore.
- Predicts five weather parameters:
  - Average Temperature
  - Maximum Temperature
  - Minimum Temperature
  - Rainfall
  - Maximum Wind Speed
- Implements Random Forest and Linear Regression.
- Compares model performance using MAE and RMSE.
- Interactive web interface using Streamlit.
- Historical weather data processing and feature engineering.
- Uses Open-Meteo API for weather data.

## 🖥️ Application Screenshot

![Weather Forecasting Dashboard](https://github.com/user-attachments/assets/fe74871e-4653-4a5f-83f5-cc2d60b80b8f)

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Open-Meteo API
- Pickle

## 🧠 Machine Learning Models

Two regression algorithms are implemented and evaluated:

1. **Random Forest Regression**
2. **Linear Regression**

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The trained models and evaluation results are saved in the `models/` directory.

## 📂 Project Structure

```text
Weather-Forecasting-ML/
│
├── data/
│   ├── indore_weather.csv
│   └── prepared_weather.csv
│
├── models/
│   ├── weather_models.pkl
│   ├── weather_model.pkl
│   └── evaluation_results.pkl
│
├── app.py
├── check_data.py
├── download_data.py
├── prepare_data.py
├── train_model.py
├── predict.py
│
├── ML-project-2.md
├── ML-project-2.pdf
├── Project_progress.md
├── .gitignore
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/tarunendrasingh-18/Weather-Forecasting-ML.git
```

### 2. Navigate to the Project Directory

```bash
cd Weather-Forecasting-ML
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment (Windows)

```powershell
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib streamlit requests
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

http://localhost:8501

## 📊 Dataset

- Location: Indore, Madhya Pradesh, India
- Historical Data Period: 2015–2025
- Data Source: Open-Meteo Historical Weather API
- Data Processing: Cleaning, feature engineering and lag-based features.

## 🚀 Future Improvements

- Extend forecasting to multiple cities.
- Experiment with advanced time-series models.
- Improve prediction accuracy through feature engineering.
- Deploy the application online.
- Add interactive weather visualizations.

## 👨‍💻 Author

**Tarunendra Singh**

B.Tech – Information Technology

IET DAVV, Indore

GitHub: https://github.com/tarunendrasingh-18

---

⭐ If you find this project interesting, consider giving it a star!
