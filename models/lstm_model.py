import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -----------------------------
# LOAD DATA
# -----------------------------

df = pd.read_excel("../data/sales_data.xlsx")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Aggregate total sales by date
df = df.groupby('Date')['Total'].sum().reset_index()

# Sort by date
df = df.sort_values('Date')

# -----------------------------
# PREPARE DATA
# -----------------------------

data = df['Total'].values.reshape(-1,1)

# Scale data
scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)

# -----------------------------
# CREATE SEQUENCES
# -----------------------------

X = []
y = []

sequence_length = 7

for i in range(sequence_length, len(scaled_data)):
    
    X.append(scaled_data[i-sequence_length:i])
    
    y.append(scaled_data[i])

X = np.array(X)

y = np.array(y)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

split_index = int(len(X) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

# -----------------------------
# BUILD LSTM MODEL
# -----------------------------

model = Sequential()

model.add(
    LSTM(
        50,
        activation='relu',
        input_shape=(X_train.shape[1], X_train.shape[2])
    )
)

model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mse'
)

# -----------------------------
# TRAIN MODEL
# -----------------------------

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=8,
    verbose=1
)

# -----------------------------
# PREDICTIONS
# -----------------------------

predictions = model.predict(X_test)

# Convert back to original scale
predictions = scaler.inverse_transform(predictions)

y_test_actual = scaler.inverse_transform(y_test)

# -----------------------------
# EVALUATION
# -----------------------------

mae = mean_absolute_error(
    y_test_actual,
    predictions
)

print("\nLSTM Model Trained Successfully!")

print(f"\nMAE: {mae}")

# -----------------------------
# VISUALIZATION
# -----------------------------

plt.figure(figsize=(12,6))

plt.plot(y_test_actual, label='Actual')

plt.plot(predictions, label='Predicted')

plt.title("LSTM Forecasting")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.savefig("../outputs/lstm_forecast.png")

plt.show()