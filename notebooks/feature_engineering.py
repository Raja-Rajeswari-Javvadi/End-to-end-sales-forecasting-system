import pandas as pd

# Load dataset
df = pd.read_excel("../data/sales_data.xlsx")

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# Aggregate sales by State and Date
df = df.groupby(['State', 'Date'])['Total'].sum().reset_index()

# Sort values
df = df.sort_values(['State', 'Date'])

# Lag Features
df['lag_1'] = df.groupby('State')['Total'].shift(1)

df['lag_7'] = df.groupby('State')['Total'].shift(7)

df['lag_30'] = df.groupby('State')['Total'].shift(30)

# Rolling Mean
df['rolling_mean_7'] = (
    df.groupby('State')['Total']
    .transform(lambda x: x.rolling(7).mean())
)

# Rolling Std
df['rolling_std_7'] = (
    df.groupby('State')['Total']
    .transform(lambda x: x.rolling(7).std())
)

# Date Features
df['day_of_week'] = df['Date'].dt.dayofweek

df['month'] = df['Date'].dt.month

df['year'] = df['Date'].dt.year

# Drop null values created by lagging
df = df.dropna()

# Display output
print(df.head())

print("\nColumns:")
print(df.columns)

print("\nDataset Shape:")
print(df.shape)