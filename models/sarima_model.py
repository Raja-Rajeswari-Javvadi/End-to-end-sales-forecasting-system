import pandas as pd

import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error

df = pd.read_excel("../data/sales_data.xlsx")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Aggregate total sales by date
df = df.groupby('Date')['Total'].sum().reset_index()

# Sort by date
df = df.sort_values('Date')

# Set Date as index
df = df.set_index('Date')

split_index = int(len(df) * 0.8)

train = df[:split_index]

test = df[split_index:]

model = SARIMAX(
    train['Total'],
    order=(1,1,1),
    seasonal_order=(1,1,1,12)
)

result = model.fit()

predictions = result.forecast(
    steps=len(test)
)


mae = mean_absolute_error(
    test['Total'],
    predictions
)

print("\nSARIMA Model Trained Successfully!")

print(f"\nMAE: {mae}")

plt.figure(figsize=(12,6))

plt.plot(test['Total'].values, label='Actual')

plt.plot(predictions.values, label='Predicted')

plt.title("SARIMA Forecasting")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.savefig("../outputs/sarima_forecast.png")

plt.show()