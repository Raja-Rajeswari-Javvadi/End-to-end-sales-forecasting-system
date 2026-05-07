import pandas as pd

from xgboost import XGBRegressor

from sklearn.metrics import mean_absolute_error

df = pd.read_excel("../data/sales_data.xlsx")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Aggregate sales
df = df.groupby(['State', 'Date'])['Total'].sum().reset_index()

# Sort
df = df.sort_values(['State', 'Date'])

df['lag_1'] = df.groupby('State')['Total'].shift(1)

df['lag_7'] = df.groupby('State')['Total'].shift(7)

df['lag_30'] = df.groupby('State')['Total'].shift(30)

df['rolling_mean_7'] = (
    df.groupby('State')['Total']
    .transform(lambda x: x.rolling(7).mean())
)

df['rolling_std_7'] = (
    df.groupby('State')['Total']
    .transform(lambda x: x.rolling(7).std())
)

df['day_of_week'] = df['Date'].dt.dayofweek

df['month'] = df['Date'].dt.month

df['year'] = df['Date'].dt.year

# Remove null rows
df = df.dropna()

features = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'day_of_week',
    'month',
    'year'
]

X = df[features]

y = df['Total']

split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print("\nModel Trained Successfully!")

print(f"\nMAE: {mae}")
import matplotlib.pyplot as plt

# -----------------------------
# VISUALIZATION
# -----------------------------

plt.figure(figsize=(12,6))

plt.plot(y_test.values, label='Actual')

plt.plot(predictions, label='Predicted')

plt.title("XGBoost Forecasting")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.savefig("../outputs/xgboost_forecast.png")

plt.show()

import joblib

joblib.dump(model, "../saved_models/xgboost_model.pkl")

print("\nModel Saved Successfully!")