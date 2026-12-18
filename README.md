# AI-Powered Logistics & Supply Chain Intelligence

## Project Overview

An end-to-end data science and machine learning project designed to analyze supply chain operations, identify delivery-risk patterns, and support logistics decision-making through interactive analytics and predictive modeling.

The project uses historical shipment data to explore delivery performance, analyze logistics trends, and estimate late-delivery risk using machine learning.

## Key Features

- **Data Cleaning:** Handles missing values, duplicate records, and data preparation.
- **Exploratory Data Analysis:** Analyzes shipping modes, delivery delays, and regional logistics performance.
- **Machine Learning:** Trains and compares classification models to estimate late-delivery risk.
- **Interactive Dashboard:** Provides shipment analytics and visualizations through Streamlit.
- **Risk Prediction:** Allows users to enter shipment details and receive a model-generated delivery-risk estimate.

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Git and GitHub

## Project Structure

```text
AI-Logistics-Intelligence/
│
├── app.py
├── data_cleaning.py
├── eda_analysis.py
├── train_model.py
├── predict_delivery.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── visualizations/
└── .gitignore
```

## Dataset

This project uses the DataCo Smart Supply Chain dataset.

The dataset contains historical order and shipment information, including shipping modes, order details, customer segments, geographical information, and delivery-related variables.

**Dataset setup:**

1. Obtain the DataCo Smart Supply Chain dataset from its original Kaggle source.
2. Place the shipment records CSV inside `data/raw/`.
3. Rename the file to `dataco_supply_chain.csv`.
4. Run the data-cleaning script before running the analysis and model-training scripts.

The dataset itself is not included in this repository.

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Logistics-Intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment on Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

Place `dataco_supply_chain.csv` in:

```text
data/raw/
```

### 6. Run the data preparation and analysis

```bash
python data_cleaning.py
python eda_analysis.py
```

### 7. Train the machine learning model

```bash
python train_model.py
```

### 8. Launch the Streamlit dashboard

```bash
python -m streamlit run app.py
```

## Machine Learning Approach

The project uses classification algorithms to estimate the dataset's `Late_delivery_risk` label.

Models explored:
- Logistic Regression
- Random Forest Classifier

Model evaluation includes:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

The risk estimate is based on the dataset's historical risk label. It should not be interpreted as a guarantee of actual future delivery performance.

## Dashboard

The Streamlit dashboard provides:
- Shipment performance analysis
- Shipping mode comparisons
- Delivery delay visualizations
- Regional performance analysis
- Interactive delivery-risk prediction

## Project Objective

To demonstrate how data analytics and machine learning can help logistics teams understand shipment performance, identify delivery-risk patterns, and make more informed operational decisions.

## Author

**Aditya Jadeja**

