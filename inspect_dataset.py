
import pandas as pd

file_path = "data/raw/dataco_supply_chain.csv"

print("=" * 60)
print("AI LOGISTICS PROJECT - DATASET VALIDATION")
print("=" * 60)

df = pd.read_csv(file_path, encoding="latin1")

print("\nDataset Loaded Successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())
