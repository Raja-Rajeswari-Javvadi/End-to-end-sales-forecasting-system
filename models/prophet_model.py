import pandas as pd

from prophet import Prophet

from sklearn.metrics import mean_absolute_error

import matplotlib.pyplot as plt

df = pd.read_excel("../data/sales_data.xlsx")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Aggregate total sales by date
df = df.groupby('Date')['Total'].sum().reset_index()

# Prophet requires columns:
# ds -> date
# y  -> target

df.columns = ['ds', 'y']

# Sort values
df = df.sort_values('ds')


split_index = int(len(df) * 0.8)

train = df[:split_index]

test = df[split_index:]

model = Prophet()

model.fit(train)

future = model.make_future_dataframe(
    periods=len(test)
)

forecast = model.predict(future)

predictions = forecast['yhat'][-len(test):].values

mae = mean_absolute_error(
    test['y'],
    predictions
)

print("\nProphet Model Trained Successfully!")

print(f"\nMAE: {mae}")

plt.figure(figsize=(12,6))

plt.plot(test['y'].values, label='Actual')

plt.plot(predictions, label='Predicted')

plt.title("Prophet Forecasting")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.savefig("../outputs/prophet_forecast.png")

plt.show()