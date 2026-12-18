
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=" * 65)
print("AI-POWERED LOGISTICS & SUPPLY CHAIN INTELLIGENCE")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# STEP 1: Load cleaned dataset

file_path = "data/processed/dataco_cleaned.csv"

df = pd.read_csv(file_path, encoding="latin1")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Create visualization folder

os.makedirs("visualizations", exist_ok=True)

# Set visualization style

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# STEP 2: Display basic information

print("\n1. DATASET OVERVIEW")
print(df.info())

print("\n2. STATISTICAL SUMMARY")
print(df.describe())

# STEP 3: Check required columns

required_columns = [
    "Shipping Mode",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Late_delivery_risk",
    "Delivery Status"
]

print("\n3. REQUIRED COLUMN VALIDATION")

for column in required_columns:
    if column in df.columns:
        print(f"{column}: Available")
    else:
        print(f"{column}: NOT FOUND")

# STEP 4: Shipping Mode Distribution

if "Shipping Mode" in df.columns:

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        x="Shipping Mode",
        order=df["Shipping Mode"].value_counts().index
    )

    plt.title("Shipping Mode Distribution")
    plt.xlabel("Shipping Mode")
    plt.ylabel("Number of Orders")
    plt.xticks(rotation=20)

    plt.tight_layout()
    plt.savefig("visualizations/shipping_mode_distribution.png")
    plt.show()

# STEP 5: Delivery Delay Analysis

if "Days for shipping (real)" in df.columns:

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df["Days for shipping (real)"].dropna(),
        bins=20,
        kde=True
    )

    plt.title("Actual Shipping Days Distribution")
    plt.xlabel("Actual Shipping Days")
    plt.ylabel("Number of Orders")

    plt.tight_layout()
    plt.savefig("visualizations/delivery_delay_analysis.png")
    plt.show()

# STEP 6: Actual vs Scheduled Delivery

actual = "Days for shipping (real)"
scheduled = "Days for shipment (scheduled)"

if actual in df.columns and scheduled in df.columns:

    comparison = df[[actual, scheduled]].dropna()

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=comparison.sample(
            min(3000, len(comparison)),
            random_state=42
        ),
        x=scheduled,
        y=actual,
        alpha=0.4
    )

    plt.title("Actual vs Scheduled Delivery Days")
    plt.xlabel("Scheduled Shipping Days")
    plt.ylabel("Actual Shipping Days")

    plt.tight_layout()
    plt.savefig("visualizations/actual_vs_scheduled_delivery.png")
    plt.show()

# STEP 7: Late Delivery Risk Distribution

if "Late_delivery_risk" in df.columns:

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="Late_delivery_risk"
    )

    plt.title("Late Delivery Risk Distribution")
    plt.xlabel("Late Delivery Risk (0 = No, 1 = Yes)")
    plt.ylabel("Number of Orders")

    plt.tight_layout()
    plt.savefig("visualizations/late_delivery_risk.png")
    plt.show()

# STEP 8: Delivery Status Analysis

if "Delivery Status" in df.columns:

    plt.figure(figsize=(11, 6))

    sns.countplot(
        data=df,
        y="Delivery Status",
        order=df["Delivery Status"].value_counts().index
    )

    plt.title("Delivery Status Analysis")
    plt.xlabel("Number of Orders")
    plt.ylabel("Delivery Status")

    plt.tight_layout()
    plt.savefig("visualizations/delivery_status_analysis.png")
    plt.show()

# STEP 9: Shipping Mode vs Actual Delivery Days

if "Shipping Mode" in df.columns and actual in df.columns:

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="Shipping Mode",
        y=actual
    )

    plt.title("Shipping Mode vs Actual Delivery Days")
    plt.xlabel("Shipping Mode")
    plt.ylabel("Actual Shipping Days")
    plt.xticks(rotation=20)

    plt.tight_layout()
    plt.savefig("visualizations/shipping_performance.png")
    plt.show()

# STEP 10: Numerical Business Insights

print("\n" + "=" * 65)
print("LOGISTICS BUSINESS INSIGHTS")
print("=" * 65)

if actual in df.columns:
    print(
        "\nAverage Actual Shipping Days:",
        round(df[actual].mean(), 2)
    )

if scheduled in df.columns:
    print(
        "Average Scheduled Shipping Days:",
        round(df[scheduled].mean(), 2)
    )

if "Late_delivery_risk" in df.columns:
    late_rate = df["Late_delivery_risk"].mean() * 100
    print("Late Delivery Risk Rate:", round(late_rate, 2), "%")

if "Shipping Mode" in df.columns:
    print("\nOrders by Shipping Mode:")
    print(df["Shipping Mode"].value_counts())

if "Delivery Status" in df.columns:
    print("\nOrders by Delivery Status:")
    print(df["Delivery Status"].value_counts())

print("\n" + "=" * 65)
print("EDA COMPLETED SUCCESSFULLY!")
print("All available graphs saved in visualizations/")
print("=" * 65)
