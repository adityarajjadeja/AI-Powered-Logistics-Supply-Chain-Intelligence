
import pandas as pd
import os

print("=" * 65)
print("AI-POWERED LOGISTICS & SUPPLY CHAIN INTELLIGENCE")
print("DATA CLEANING AND PREPROCESSING")
print("=" * 65)

# STEP 1: Load raw dataset

input_file = "data/raw/dataco_supply_chain.csv"
output_file = "data/processed/dataco_cleaned.csv"

df = pd.read_csv(input_file, encoding="latin1")

print("\n1. ORIGINAL DATASET")
print("Original Shape:", df.shape)

# STEP 2: Clean column names

df.columns = df.columns.str.strip()

# STEP 3: Remove duplicate records

duplicates = df.duplicated().sum()

print("\n2. DUPLICATE RECORDS")
print("Duplicates Found:", duplicates)

df = df.drop_duplicates()

# STEP 4: Check missing values

print("\n3. MISSING VALUES BEFORE CLEANING")
print(df.isnull().sum().sort_values(ascending=False).head(15))

# STEP 5: Remove rows with missing prediction target

target = "Late_delivery_risk"

if target in df.columns:
    missing_target = df[target].isnull().sum()
    df = df.dropna(subset=[target])
    print("\nRows removed due to missing target:", missing_target)
else:
    print("\nWARNING: Late_delivery_risk column not found!")

# STEP 6: Handle missing numerical values

numeric_columns = df.select_dtypes(include="number").columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# STEP 7: Handle missing categorical values

categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna("Unknown")

# STEP 8: Convert date columns

date_columns = [
    "order date (DateOrders)",
    "shipping date (DateOrders)"
]

for column in date_columns:
    if column in df.columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce"
        )

# STEP 9: Final dataset information

print("\n4. CLEANED DATASET")
print("Final Shape:", df.shape)

print("\nRemaining Missing Values:",
      df.isnull().sum().sum())

print("\n5. IMPORTANT LOGISTICS COLUMNS")

important_columns = [
    "Shipping Mode",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Late_delivery_risk",
    "Delivery Status"
]

for column in important_columns:
    if column in df.columns:
        print(column, ":", df[column].dtype)

# STEP 10: Save cleaned dataset

os.makedirs("data/processed", exist_ok=True)

df.to_csv(output_file, index=False)

print("\n6. DATASET SAVED SUCCESSFULLY!")
print("Saved Location:", output_file)

print("\nDATA CLEANING COMPLETED!")
print("=" * 65)
