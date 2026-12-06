import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv")

df = df.drop(columns=[c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns])
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

for col in df.columns:
    if df[col].isnull().any():
        if df[col].dtype.kind in "if":
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

target_col = "ProdTaken"
X = df.drop(columns=[target_col])
y = df[target_col]

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("Train shape:", Xtrain.shape, "| Test shape:", Xtest.shape)
