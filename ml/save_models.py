"""Train and save the models used by the insurance prediction website."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def main():
    model_directory = Path(__file__).resolve().parent
    insurance_data = pd.read_csv(model_directory / "insurance.csv")
    cleaned_insurance_data = insurance_data.drop_duplicates().copy()
    numeric_columns = ["age", "bmi", "children", "charges"]
    cleaned_insurance_data[numeric_columns] = cleaned_insurance_data[
        numeric_columns
    ].apply(pd.to_numeric)

    cleaned_insurance_data["is_female"] = cleaned_insurance_data["sex"].map(
        {"male": 0, "female": 1}
    )
    cleaned_insurance_data["is_smoker"] = cleaned_insurance_data["smoker"].map(
        {"no": 0, "yes": 1}
    )
    cleaned_insurance_data["region_southeast"] = (
        cleaned_insurance_data["region"] == "southeast"
    ).astype(int)
    cleaned_insurance_data["bmi_category_Obese"] = (
        cleaned_insurance_data["bmi"] >= 30
    ).astype(int)

    feature_columns = [
        "age", "is_female", "bmi", "children", "is_smoker",
        "region_southeast", "bmi_category_Obese",
    ]
    insurance_features = cleaned_insurance_data[feature_columns]
    insurance_charges = cleaned_insurance_data["charges"]
    training_features, test_features, training_charges, test_charges = (
        train_test_split(
            insurance_features, insurance_charges, test_size=0.33, random_state=42,
        )
    )

    columns_to_scale = ["age", "bmi", "children"]
    feature_scaler = StandardScaler()
    training_features = training_features.copy()
    test_features = test_features.copy()
    training_features[columns_to_scale] = feature_scaler.fit_transform(
        training_features[columns_to_scale]
    )
    test_features[columns_to_scale] = feature_scaler.transform(
        test_features[columns_to_scale]
    )

    linear_regression_model = LinearRegression()
    linear_regression_model.fit(training_features, training_charges)
    joblib.dump(linear_regression_model, model_directory / "insurance_model.pkl")

    decision_tree_model = DecisionTreeRegressor(
        max_depth=4, min_samples_leaf=10, random_state=42,
    )
    decision_tree_model.fit(training_features, training_charges)
    joblib.dump(decision_tree_model, model_directory / "decision_tree.pkl")

    random_forest_model = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=3,
        random_state=42, n_jobs=1,
    )
    random_forest_model.fit(training_features, training_charges)
    joblib.dump(random_forest_model, model_directory / "random_forest.pkl")

    support_vector_regression_model = SVR(C=10000, epsilon=100, gamma="scale")
    support_vector_regression_model.fit(training_features, training_charges)
    joblib.dump(support_vector_regression_model, model_directory / "svr.pkl")

    nearest_neighbors_model = KNeighborsRegressor(
        n_neighbors=15, weights="distance",
    )
    nearest_neighbors_model.fit(training_features, training_charges)
    joblib.dump(nearest_neighbors_model, model_directory / "knn.pkl")
    joblib.dump(feature_scaler, model_directory / "scaler.pkl")

    model_results = []
    for model_name, trained_model in [
        ("Linear Regression", linear_regression_model),
        ("Decision Tree", decision_tree_model),
        ("Random Forest", random_forest_model),
        ("Support Vector Regression", support_vector_regression_model),
        ("K-Nearest Neighbors", nearest_neighbors_model),
    ]:
        predictions = trained_model.predict(test_features)
        squared_error = mean_squared_error(test_charges, predictions)
        model_results.append({
            "name": model_name,
            "r2": float(r2_score(test_charges, predictions)),
            "mae": float(mean_absolute_error(test_charges, predictions)),
            "mse": float(squared_error),
            "rmse": float(squared_error ** 0.5),
        })

    evaluation_report = {
        "default_model": "Linear Regression",
        "training_samples": len(training_features),
        "test_samples": len(test_features),
        "total_samples": len(cleaned_insurance_data),
        "dataset_samples": len(insurance_data),
        "models": model_results,
    }
    (model_directory / "model_metrics.json").write_text(
        json.dumps(evaluation_report, indent=2), encoding="utf-8",
    )

    print(f"Saved trained models and evaluation scores to {model_directory}")
    print(
        "Files: insurance_model.pkl, decision_tree.pkl, random_forest.pkl, "
        "svr.pkl, knn.pkl, scaler.pkl, model_metrics.json"
    )


if __name__ == "__main__":
    main()
