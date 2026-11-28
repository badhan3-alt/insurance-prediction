from django.urls import path
from .views import model_evaluation, predict_insurance

urlpatterns = [
    path("models/", model_evaluation, name="model-evaluation"),
    path(
        "predict/",
        predict_insurance,
        name="predict"
    ),
]
