import pandas as pd

RAW_PATH = "tourism_project/data/tourism.csv"

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# Remove unnecessary index column if present
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Validate expected columns
expected_columns = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome"
]

missing = [c for c in expected_columns if c not in df.columns]

if missing:
    raise ValueError(
        f"Dataset is missing expected columns: {missing}"
    )

# Dataset validation summary
print("Dataset validated successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("Columns:", list(df.columns))

# Check target variable distribution
print("\nProduct Purchase Distribution:")
print(df["ProdTaken"].value_counts())

print("\nTarget Variable Percentage:")
print(
    df["ProdTaken"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)
