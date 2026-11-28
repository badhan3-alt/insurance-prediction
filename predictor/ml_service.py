"""Load a saved model and predict insurance charges."""

import json

import joblib
import pandas as pd
from django.conf import settings

MODEL_FILES = {
    "Linear Regression": "insurance_model.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Support Vector Regression": "svr.pkl",
    "K-Nearest Neighbors": "knn.pkl",
}

TRAINING_MESSAGE = (
    "Trained models are unavailable. Run python ml/save_models.py."
)


class ModelArtifactsUnavailable(Exception):
    """Training artifacts are missing, unreadable, or inconsistent."""


def get_model_evaluation():
    """Return the test results saved by the notebook."""
    try:
        evaluation_file = settings.BASE_DIR / "ml" / "model_metrics.json"
        return json.loads(evaluation_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ModelArtifactsUnavailable(TRAINING_MESSAGE) from error


def predict_charge(health_profile):
    """Predict with the selected model, using Linear Regression by default."""
    model_name = health_profile.get("model", "Linear Regression")
    model_file = MODEL_FILES[model_name]
    model_directory = settings.BASE_DIR / "ml"
    try:
        selected_model = joblib.load(model_directory / model_file)
        feature_scaler = joblib.load(model_directory / "scaler.pkl")
    except Exception as error:
        raise ModelArtifactsUnavailable(TRAINING_MESSAGE) from error

    patient_features = pd.DataFrame([{
        "age": health_profile["age"],
        "is_female": int(health_profile["sex"] == "female"),
        "bmi": health_profile["bmi"],
        "children": health_profile["children"],
        "is_smoker": int(health_profile["smoker"] == "yes"),
        "region_southeast": int(health_profile["region"] == "southeast"),
        "bmi_category_Obese": int(health_profile["bmi"] >= 30),
    }])
    columns_to_scale = ["age", "bmi", "children"]
    patient_features[columns_to_scale] = feature_scaler.transform(
        patient_features[columns_to_scale]
    )
    predicted_charge = selected_model.predict(patient_features)[0]
    return {
        "success": True,
        "predicted_charge": round(float(predicted_charge), 2),
        "model_name": model_name,
    }
