import pandas as pd

df = pd.read_csv("data/indore_weather.csv")

print("Dataset shape:", df.shape)

print("\nAll columns:")
for column in df.columns:
    print("-", column)

print("\nMissing values:")
print(df.isnull().sum())

print("\nFirst 5 rows:")
print(df.head())