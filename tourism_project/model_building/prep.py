import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"

def prepare_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset with shape: {df.shape}")

    # Drop unnecessary identifier/index columns if present
    cols_to_drop = [col for col in ["Unnamed: 0", "CustomerID"] if col in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    # Clean inconsistent category labels
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

    # Drop duplicate rows and any missing values
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)

    # Separate features and target
    target_col = "ProdTaken"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Stratified train-test split (80/20)
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save splits locally for GitHub Actions artifact upload
    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print("Data preparation complete. Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv.")
    print(f"Train shape: {Xtrain.shape}, Test shape: {Xtest.shape}")

if __name__ == "__main__":
    prepare_data()
