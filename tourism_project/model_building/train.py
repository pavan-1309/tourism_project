import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.metrics import classification_report, accuracy_score, f1_score, recall_score, precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configure MLflow tracking server (started in the GitHub Actions workflow)
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("tourism-package-prediction-experiment")

def train_model():
    # Load train and test splits from the workflow artifact
    Xtrain = pd.read_csv("Xtrain.csv")
    Xtest = pd.read_csv("Xtest.csv")
    ytrain = pd.read_csv("ytrain.csv").squeeze()
    ytest = pd.read_csv("ytest.csv").squeeze()

    numeric_features = [
        "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
        "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
        "Passport", "PitchSatisfactionScore", "OwnCar",
        "NumberOfChildrenVisiting", "MonthlyIncome"
    ]
    categorical_features = [
        "TypeofContact", "Occupation", "Gender",
        "ProductPitched", "MaritalStatus", "Designation"
    ]

    # Compute class weight to handle target imbalance (~80.7% vs ~19.3%)
    class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

    preprocessor = make_column_transformer(
        (StandardScaler(), numeric_features),
        (OneHotEncoder(handle_unknown="ignore"), categorical_features)
    )

    xgb_model = xgb.XGBClassifier(
        scale_pos_weight=class_weight,
        random_state=42,
        eval_metric="logloss"
    )

    model_pipeline = make_pipeline(preprocessor, xgb_model)

    param_grid = {
        "xgbclassifier__n_estimators": [50, 100, 150],
        "xgbclassifier__max_depth": [3, 5, 7],
        "xgbclassifier__learning_rate": [0.05, 0.1],
        "xgbclassifier__colsample_bytree": [0.6, 0.8]
    }

    with mlflow.start_run():
        grid_search = GridSearchCV(
            model_pipeline,
            param_grid,
            cv=5,
            scoring="f1",
            n_jobs=-1
        )
        grid_search.fit(Xtrain, ytrain)

        # Log every hyperparameter combination as a nested MLflow run
        results = grid_search.cv_results_
        for i in range(len(results["params"])):
            with mlflow.start_run(nested=True):
                mlflow.log_params(results["params"][i])
                mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])
                mlflow.log_metric("std_cv_f1", results["std_test_score"][i])

        # Log best parameters
        best_model = grid_search.best_estimator_
        mlflow.log_params(grid_search.best_params_)

        # Evaluate on train and test sets
        y_pred_train = best_model.predict(Xtrain)
        y_pred_test = best_model.predict(Xtest)

        metrics = {
            "train_accuracy": accuracy_score(ytrain, y_pred_train),
            "train_f1": f1_score(ytrain, y_pred_train),
            "test_accuracy": accuracy_score(ytest, y_pred_test),
            "test_precision": precision_score(ytest, y_pred_test),
            "test_recall": recall_score(ytest, y_pred_test),
            "test_f1": f1_score(ytest, y_pred_test),
        }
        mlflow.log_metrics(metrics)

        print("Best Parameters:", grid_search.best_params_)
        print("\nTest Classification Report:")
        print(classification_report(ytest, y_pred_test))

        # Save the best model into deployment folder for Git commit
        os.makedirs("tourism_project/deployment", exist_ok=True)
        model_path = "tourism_project/deployment/best_tourism_model_v1.joblib"
        joblib.dump(best_model, model_path)
        mlflow.log_artifact(model_path, artifact_path="model")
        print(f"Best model saved to {model_path}")

if __name__ == "__main__":
    train_model()
