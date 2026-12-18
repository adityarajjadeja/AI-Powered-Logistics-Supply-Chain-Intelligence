
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("=" * 70)
print("AI-POWERED LOGISTICS & SUPPLY CHAIN INTELLIGENCE")
print("MACHINE LEARNING - DELIVERY DELAY PREDICTION")
print("=" * 70)

# STEP 1: LOAD DATASET

file_path = "data/processed/dataco_cleaned.csv"

df = pd.read_csv(file_path, encoding="latin1")

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# STEP 2: CHECK TARGET COLUMN

target = "Late_delivery_risk"

if target not in df.columns:
    raise ValueError(
        "Target column Late_delivery_risk not found!"
    )

df = df.dropna(subset=[target]).copy()

# Convert target into numeric values

df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[target])

# STEP 3: SELECT PREDICTION FEATURES

# These fields should be available at or before shipment planning.
# Actual delivery outcomes are deliberately excluded.

numeric_features = [
    "Days for shipment (scheduled)",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Product Price",
    "Product Category Id"
]

categorical_features = [
    "Shipping Mode",
    "Type",
    "Customer Segment",
    "Market",
    "Department Name",
    "Category Name",
    "Order Region",
    "Order Country"
]

# Add order-date features if available

date_column = "order date (DateOrders)"

if date_column in df.columns:

    order_dates = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    df["Order_Month"] = order_dates.dt.month
    df["Order_DayOfWeek"] = order_dates.dt.dayofweek

    numeric_features.extend([
        "Order_Month",
        "Order_DayOfWeek"
    ])

# Keep only features that actually exist

numeric_features = [
    col for col in numeric_features
    if col in df.columns
]

categorical_features = [
    col for col in categorical_features
    if col in df.columns
]

feature_columns = numeric_features + categorical_features

if not numeric_features or not categorical_features:
    print("Available numerical features:", numeric_features)
    print("Available categorical features:", categorical_features)

if not feature_columns:
    raise ValueError("No usable prediction features were found!")

print("\nSelected Numerical Features:")
print(numeric_features)

print("\nSelected Categorical Features:")
print(categorical_features)

X = df[feature_columns].copy()
y = df[target].astype(int)

# STEP 4: CHECK TARGET DISTRIBUTION

print("\nTarget Distribution:")
print(y.value_counts())

print("\nTarget Percentages:")
print((y.value_counts(normalize=True) * 100).round(2))

# STEP 5: TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# STEP 6: PREPROCESSING

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

# STEP 7: DEFINE MACHINE LEARNING MODELS

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

# STEP 8: TRAIN AND EVALUATE MODELS

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    print("\nMODEL PERFORMANCE")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    trained_models[model_name] = pipeline

# STEP 9: COMPARE MODELS

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# STEP 10: SELECT BEST MODEL

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# STEP 11: SAVE BEST MODEL

os.makedirs("models", exist_ok=True)

model_bundle = {
    "model": best_model,
    "model_name": best_model_name,
    "feature_columns": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": target
}

joblib.dump(
    model_bundle,
    "models/delivery_delay_model.pkl"
)

# Save comparison results

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Location: models/delivery_delay_model.pkl")

print("\nCOMPARISON SAVED!")
print("Location: models/model_comparison.csv")

print("\n" + "=" * 70)
print("MACHINE LEARNING TRAINING COMPLETED!")
print("=" * 70)
