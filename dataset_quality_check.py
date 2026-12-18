
import pandas as pd
import os

# ==========================================
# 1. LOAD ORIGINAL DATASET
# ==========================================

file_path = "data/raw/dataco_supply_chain.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        "DataCo dataset not found in data/raw/"
    )

df = pd.read_csv(
    file_path,
    encoding="latin1",
    low_memory=False
)

print("=" * 60)
print("DATA QUALITY ASSESSMENT")
print("=" * 60)

# ==========================================
# 2. MISSING VALUE ANALYSIS
# ==========================================

print("\n1. MISSING VALUE ANALYSIS")

missing = df.isnull().sum()
missing = missing[missing > 0]

if missing.empty:
    print("No missing values found.")
else:
    print(missing.sort_values(ascending=False))

# ==========================================
# 3. DUPLICATE ANALYSIS
# ==========================================

print("\n2. DUPLICATE ANALYSIS")

print("Total duplicate rows:", df.duplicated().sum())

# ==========================================
# 4. CHECK IMPORTANT COLUMNS
# ==========================================

print("\n3. IMPORTANT COLUMN CHECK")

important_columns = [
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Delivery Status",
    "Late_delivery_risk",
    "Shipping Mode",
    "Order City",
    "Order Country",
    "shipping date (DateOrders)",
    "order date (DateOrders)",
    "Order Item Quantity",
    "Sales"
]

for column in important_columns:
    if column in df.columns:
        print("[FOUND]", column)
    else:
        print("[NOT FOUND]", column)

# ==========================================
# 5. DATA TYPE CHECK
# ==========================================

print("\n4. DATA TYPE CHECK")

print(df.dtypes)

# ==========================================
# 6. DELIVERY DURATION CHECK
# ==========================================

print("\n5. DELIVERY DURATION CHECK")

actual_col = "Days for shipping (real)"
scheduled_col = "Days for shipment (scheduled)"

if actual_col in df.columns:
    actual = pd.to_numeric(
        df[actual_col], errors="coerce"
    )

    print("Actual delivery duration:")
    print(actual.describe())

    print("Invalid or missing actual durations:",
          (actual.isna() | (actual < 0)).sum())

if scheduled_col in df.columns:
    scheduled = pd.to_numeric(
        df[scheduled_col], errors="coerce"
    )

    print("\nScheduled delivery duration:")
    print(scheduled.describe())

    print("Invalid or missing scheduled durations:",
          (scheduled.isna() | (scheduled < 0)).sum())

# ==========================================
# 7. DELIVERY STATUS ANALYSIS
# ==========================================

print("\n6. DELIVERY STATUS ANALYSIS")

if "Delivery Status" in df.columns:
    print(df["Delivery Status"].value_counts(dropna=False))

# ==========================================
# 8. LATE DELIVERY RISK ANALYSIS
# ==========================================

print("\n7. LATE DELIVERY RISK ANALYSIS")

if "Late_delivery_risk" in df.columns:
    print(df["Late_delivery_risk"].value_counts(dropna=False))

    print("\nRisk percentages:")
    print(
        df["Late_delivery_risk"]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
    )

# ==========================================
# 9. COMPARE ACTUAL AND SCHEDULED DELIVERY
# ==========================================

print("\n8. ACTUAL VS SCHEDULED DELIVERY")

if actual_col in df.columns and scheduled_col in df.columns:

    actual = pd.to_numeric(df[actual_col], errors="coerce")
    scheduled = pd.to_numeric(df[scheduled_col], errors="coerce")

    valid = actual.notna() & scheduled.notna()

    delayed = actual > scheduled

    print("Valid records:", valid.sum())
    print("Records delivered later than scheduled:",
          (delayed & valid).sum())

    print("Records delivered on or before schedule:",
          ((~delayed) & valid).sum())

    if "Late_delivery_risk" in df.columns:
        risk = pd.to_numeric(
            df["Late_delivery_risk"], errors="coerce"
        )

        comparison = pd.DataFrame({
            "Actual_Late": delayed[valid].astype(int),
            "Recorded_Risk": risk[valid]
        })

        print("\nComparison of actual delay and recorded risk:")
        print(pd.crosstab(
            comparison["Actual_Late"],
            comparison["Recorded_Risk"],
            dropna=False
        ))

# ==========================================
# 10. IDENTIFY SENSITIVE COLUMNS
# ==========================================

print("\n9. POTENTIALLY SENSITIVE COLUMNS")

sensitive_keywords = [
    "email",
    "password",
    "customer_fname",
    "customer_lname",
    "customer_street",
    "customer_zipcode",
    "customer_password"
]

for column in df.columns:
    if any(
        keyword in column.lower()
        for keyword in sensitive_keywords
    ):
        print("Review for exclusion:", column)

# ==========================================
# 11. SAVE QUALITY REPORT
# ==========================================

os.makedirs("reports", exist_ok=True)

quality_report = pd.DataFrame({
    "Column": df.columns,
    "Data_Type": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values,
    "Missing_Percentage": (
        df.isnull().mean().values * 100
    ).round(2),
    "Unique_Values": df.nunique().values
})

quality_report.to_csv(
    "reports/data_quality_report.csv",
    index=False
)

print("\nQuality report saved successfully!")

print("\n" + "=" * 60)
print("DATA QUALITY ASSESSMENT COMPLETED")
print("=" * 60)
