
import pandas as pd

# Define the dataset path
RAW_PATH = "tourism_project/data/tourism.csv"

# Load the dataset
df = pd.read_csv(RAW_PATH)

# List of required columns
expected_columns = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

# Check for missing columns
missing = [c for c in expected_columns if c not in df.columns]

# Raise an error if any required column is missing
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

# Display dataset details
print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))

# Display target variable distribution
print("ProdTaken distribution:")
print(df["ProdTaken"].value_counts())
