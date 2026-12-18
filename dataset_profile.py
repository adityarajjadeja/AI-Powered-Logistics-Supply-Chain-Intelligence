
import pandas as pd
import os

# ======================================
# 1. LOAD DATASET
# ======================================

file_path = "data/raw/dataco_supply_chain.csv"

if not os.path.exists(file_path):
    print("Dataset not found!")
    raise SystemExit

df = pd.read_csv(
    file_path,
    encoding="latin1",
    low_memory=False
)

print("\n========== DATASET OVERVIEW ==========")

# ======================================
# 2. DATASET SIZE
# ======================================

print("\nTotal Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# ======================================
# 3. COLUMN INFORMATION
# ======================================

print("\n========== COLUMN NAMES ==========")

for column in df.columns:
    print(column)

# ======================================
# 4. DATA TYPES
# ======================================

print("\n========== DATA TYPES ==========")

print(df.dtypes)

# ======================================
# 5. MISSING VALUES
# ======================================

print("\n========== MISSING VALUES ==========")

missing_values = df.isnull().sum()

missing_values = missing_values[missing_values > 0]

if len(missing_values) > 0:
    print(missing_values.sort_values(ascending=False))
else:
    print("No missing values found!")

# ======================================
# 6. DUPLICATE RECORDS
# ======================================

print("\n========== DUPLICATE RECORDS ==========")

duplicates = df.duplicated().sum()

print("Total Duplicate Rows:", duplicates)

# ======================================
# 7. NUMERICAL COLUMN SUMMARY
# ======================================

print("\n========== NUMERICAL SUMMARY ==========")

print(df.describe())

# ======================================
# 8. CATEGORICAL COLUMN SUMMARY
# ======================================

print("\n========== CATEGORICAL SUMMARY ==========")

print(df.describe(include="object").T)

# ======================================
# 9. TARGET COLUMN CHECK
# ======================================

print("\n========== DELIVERY STATUS ==========")

if "Delivery Status" in df.columns:
    print(df["Delivery Status"].value_counts())

if "Late_delivery_risk" in df.columns:
    print("\nLate Delivery Risk:")
    print(df["Late_delivery_risk"].value_counts())

# ======================================
# 10. SAVE PROFILE REPORT
# ======================================

os.makedirs("reports", exist_ok=True)

profile = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isnull().sum().values,
    "Unique Values": df.nunique().values
})

profile.to_csv(
    "reports/dataset_profile.csv",
    index=False
)

print("\nProfile saved to reports/dataset_profile.csv")

print("\n========== ANALYSIS COMPLETED ==========")
