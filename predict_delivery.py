
import pandas as pd
import joblib

print("=" * 60)
print("AI LOGISTICS - DELIVERY DELAY PREDICTION SYSTEM")
print("=" * 60)

# Load trained model

model_bundle = joblib.load(
    "models/delivery_delay_model.pkl"
)

model = model_bundle["model"]

numeric_features = model_bundle["numeric_features"]
categorical_features = model_bundle["categorical_features"]

print("\nModel Loaded Successfully!")
print("Selected Model:", model_bundle["model_name"])

print("\nEnter shipment information below.")
print("Press ENTER to use the model's default imputation.")

shipment = {}

# Collect numerical inputs

for column in numeric_features:

    value = input(f"\nEnter {column}: ").strip()

    if value == "":
        shipment[column] = float("nan")
    else:
        try:
            shipment[column] = float(value)
        except ValueError:
            print("Invalid number. Using missing value.")
            shipment[column] = float("nan")

# Collect categorical inputs

for column in categorical_features:

    value = input(f"\nEnter {column}: ").strip()

    shipment[column] = value if value else None

# Prepare prediction data

input_data = pd.DataFrame(
    [shipment],
    columns=model_bundle["feature_columns"]
)

# Predict delivery risk

prediction = model.predict(input_data)[0]

probability = model.predict_proba(input_data)[0][1]

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

if prediction == 1:
    print("RESULT: HIGH DELIVERY RISK")
else:
    print("RESULT: LOW DELIVERY RISK")

print(
    "Predicted risk probability:",
    round(probability * 100, 2),
    "%"
)

print("\nPrediction generated successfully!")
print("=" * 60)
