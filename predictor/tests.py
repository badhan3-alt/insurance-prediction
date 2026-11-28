import math
from unittest.mock import Mock, patch

import joblib
from django.conf import settings
from django.test import SimpleTestCase

from predictor.ml_service import (
    ModelArtifactsUnavailable,
    get_model_evaluation,
    predict_charge,
)


class FeatureEncodingTests(SimpleTestCase):
    def test_features_preserve_decimal_bmi_and_use_same_obesity_boundary(self):
        profiles = [
            {
                "age": 35, "sex": "female", "bmi": 29.95,
                "children": 2, "smoker": "yes", "region": "southeast",
            },
            {
                "age": 24, "sex": "male", "bmi": 30.0,
                "children": 0, "smoker": "no", "region": "northwest",
            },
        ]

        scaler = joblib.load(settings.BASE_DIR / "ml" / "scaler.pkl")
        scale_columns = ["age", "bmi", "children"]
        estimator = Mock()
        estimator.predict.return_value = [123.45]

        def load_artifact(path):
            return scaler if path.name == "scaler.pkl" else estimator

        with patch("predictor.ml_service.joblib.load", side_effect=load_artifact):
            for profile in profiles:
                self.assertEqual(predict_charge(profile)["predicted_charge"], 123.45)

        for index, call in enumerate(estimator.predict.call_args_list):
            features = call.args[0]
            with self.subTest(bmi=profiles[index]["bmi"]):
                self.assertEqual(list(features.columns), [
                    "age", "is_female", "bmi", "children", "is_smoker",
                    "region_southeast", "bmi_category_Obese",
                ])
                self.assertEqual(features.iloc[0]["is_female"], [1, 0][index])
                self.assertEqual(features.iloc[0]["is_smoker"], [1, 0][index])
                self.assertEqual(features.iloc[0]["region_southeast"], [1, 0][index])
                self.assertEqual(features.iloc[0]["bmi_category_Obese"], [0, 1][index])
                numeric = scaler.inverse_transform(features[scale_columns])[0]
                for column, value in zip(scale_columns, numeric):
                    self.assertAlmostEqual(value, profiles[index][column])


class ModelApiTests(SimpleTestCase):
    model_names = {
        "Linear Regression", "Decision Tree", "Random Forest",
        "Support Vector Regression", "K-Nearest Neighbors",
    }
    profile = {
        "age": 35,
        "sex": "female",
        "bmi": 26.7,
        "children": 2,
        "smoker": "no",
        "region": "southeast",
    }

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.evaluation = get_model_evaluation()

    def predict(self, data=None, url="/api/predict/"):
        return self.client.post(
            url, data if data is not None else self.profile,
            content_type="application/json",
        )

    def test_evaluation_lists_all_models_with_finite_metrics(self):
        response = self.client.get("/api/models/")

        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertEqual({row["name"] for row in report["models"]}, self.model_names)
        self.assertEqual(
            report["training_samples"] + report["test_samples"],
            report["total_samples"],
        )
        self.assertLessEqual(report["total_samples"], report["dataset_samples"])
        for row in report["models"]:
            with self.subTest(model=row["name"]):
                self.assertNotIn("id", row)
                for metric in ["r2", "mae", "mse", "rmse"]:
                    self.assertTrue(math.isfinite(row[metric]), metric)
                self.assertGreaterEqual(row["mae"], 0)
                self.assertGreaterEqual(row["rmse"], 0)
                self.assertAlmostEqual(row["rmse"] ** 2, row["mse"], delta=1.0)

    def test_linear_regression_remains_the_default_model(self):
        response = self.predict()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.evaluation["default_model"], "Linear Regression")
        self.assertEqual(response.json()["model_name"], "Linear Regression")
        self.assertNotIn("model", response.json())

    def test_each_saved_model_can_make_a_prediction(self):
        charges = []
        for name in sorted(self.model_names):
            with self.subTest(model=name):
                response = self.predict({**self.profile, "model": name})
                self.assertEqual(response.status_code, 200)
                prediction = response.json()
                self.assertTrue(prediction["success"])
                self.assertEqual(prediction["model_name"], name)
                self.assertTrue(math.isfinite(prediction["predicted_charge"]))
                charges.append(prediction["predicted_charge"])
        self.assertGreater(len(set(charges)), 1)

    def test_legacy_prediction_route_remains_available(self):
        api_response = self.predict()
        legacy_response = self.predict(url="/predict/")

        self.assertEqual(legacy_response.status_code, 200)
        self.assertEqual(legacy_response.json(), api_response.json())

    def test_unknown_model_is_a_validation_error(self):
        response = self.predict({**self.profile, "model": "missing_model"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("model", response.json())

    def test_removed_models_are_not_advertised_or_available_for_prediction(self):
        home = self.client.get("/")
        evaluation = self.client.get("/api/models/")

        self.assertEqual(home.status_code, 200)
        self.assertEqual(evaluation.status_code, 200)
        for name in [
            "Gradient Boosting", "Lasso Regression", "Ridge Regression",
        ]:
            with self.subTest(model=name):
                self.assertNotContains(home, name)
                self.assertNotEqual(name, evaluation.json()["default_model"])
                self.assertNotIn(
                    name, {row["name"] for row in evaluation.json()["models"]},
                )
                response = self.predict({**self.profile, "model": name})
                self.assertEqual(response.status_code, 400)
                self.assertIn("model", response.json())

    def test_invalid_profile_returns_field_errors(self):
        response = self.predict({
            **self.profile, "age": 0, "children": -1, "sex": "unknown",
        })

        self.assertEqual(response.status_code, 400)
        for field in ["age", "children", "sex"]:
            self.assertIn(field, response.json())

    def test_non_finite_bmi_is_rejected_before_prediction(self):
        for value in ["NaN", "inf", "-inf"]:
            with self.subTest(bmi=value):
                response = self.predict({**self.profile, "bmi": value})
                self.assertEqual(response.status_code, 400)
                self.assertIn("bmi", response.json())

    def test_prediction_endpoint_requires_post(self):
        self.assertEqual(self.client.get("/api/predict/").status_code, 405)

    def test_home_renders_model_choices_and_evaluations(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["model_evaluation"], self.evaluation)
        for row in self.evaluation["models"]:
            self.assertContains(response, row["name"])
            self.assertContains(response, f'value="{row["name"]}"')

    def test_missing_model_file_returns_actionable_api_error(self):
        with patch("predictor.ml_service.joblib.load", side_effect=FileNotFoundError):
            response = self.predict()

        self.assertEqual(response.status_code, 503)
        self.assertIn("Run python ml/save_models.py.", response.json()["detail"])

    def test_missing_models_return_actionable_api_error(self):
        with patch(
            "predictor.views.predict_charge",
            side_effect=ModelArtifactsUnavailable("Run python ml/save_models.py."),
        ):
            response = self.predict()

        self.assertEqual(response.status_code, 503)
        self.assertIn("Run python ml/save_models.py.", response.json()["detail"])

    def test_missing_evaluation_returns_actionable_api_error(self):
        with patch(
            "predictor.views.get_model_evaluation",
            side_effect=ModelArtifactsUnavailable("Run python ml/save_models.py."),
        ):
            response = self.client.get("/api/models/")

        self.assertEqual(response.status_code, 503)
        self.assertIn("Run python ml/save_models.py.", response.json()["detail"])

    def test_home_remains_available_when_models_need_training(self):
        with patch(
            "predictor.views.get_model_evaluation",
            side_effect=ModelArtifactsUnavailable("Run python ml/save_models.py."),
        ):
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context["model_evaluation"])
        self.assertContains(response, "Run python ml/save_models.py.")
