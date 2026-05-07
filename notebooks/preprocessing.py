import pandas as pd

# Load dataset
df = pd.read_excel("../data/sales_data.xlsx")

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Sort values by date
df = df.sort_values('Date')

# Check dataset info
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())
# Aggregate sales by State and Date
state_df = df.groupby(['State', 'Date'])['Total'].sum().reset_index()

print("\nGrouped Data:")
print(state_df.head())