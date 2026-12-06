
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset
df = pd.read_csv("tourism_project/data/tourism.csv")

# Drop unnecessary columns if present
df = df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns])

# Correct inconsistent gender values
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# Handle missing values
for col in df.columns:
    if df[col].isnull().any():
        if df[col].dtype.kind in "if":
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

# Separate features and target variable
target_col = "ProdTaken"
X = df.drop(columns=[target_col])
y = df[target_col]

# Split data into training and testing sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Save the train and test datasets
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

# Display dataset split information
print("Data prepared: train/test splits written.")
print("Train shape:", Xtrain.shape, "| Test shape:", Xtest.shape)
