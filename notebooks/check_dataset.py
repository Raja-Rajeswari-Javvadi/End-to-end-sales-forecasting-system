import pandas as pd

df = pd.read_excel("../data/sales_data.xlsx")

print(df.head())
print(df.columns)
print(df.info())
print(df.isnull().sum())