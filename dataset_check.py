
import pandas as pd
import os

# Dataset location
file_path = "data/raw/dataco_supply_chain.csv"

# Check whether file exists
if not os.path.exists(file_path):
    print("ERROR: Dataset file not found!")
else:
    print("Dataset found successfully!")

    # Load dataset
    df = pd.read_csv(file_path, encoding="latin1")

    print("\nDATASET INFORMATION")
    print("-------------------------")

    print("Total Rows:", df.shape[0])
    print("Total Columns:", df.shape[1])

    print("\nFIRST 5 RECORDS:")
    print(df.head())

    print("\nCOLUMN NAMES:")
    print(df.columns.tolist())

    print("\nDATA TYPES:")
    print(df.dtypes)

    print("\nDATASET LOADED SUCCESSFULLY!")
