from django.shortcuts import render
from rest_framework.decorators import api_view
from rest_framework.response import Response

from .ml_service import (
    ModelArtifactsUnavailable,
    get_model_evaluation,
    predict_charge,
)
from .serializers import PredictionSerializer


def home(request):
    try:
        page_context = {"model_evaluation": get_model_evaluation(), "model_error": ""}
    except ModelArtifactsUnavailable as error:
        page_context = {"model_evaluation": None, "model_error": str(error)}
    return render(request, "predictor/index.html", page_context)


@api_view(["GET"])
def model_evaluation(request):
    try:
        return Response(get_model_evaluation())
    except ModelArtifactsUnavailable as error:
        return Response({"detail": str(error)}, status=503)


@api_view(["POST"])
def predict_insurance(request):
    prediction_serializer = PredictionSerializer(data=request.data)
    if not prediction_serializer.is_valid():
        return Response(prediction_serializer.errors, status=400)

    try:
        return Response(predict_charge(prediction_serializer.validated_data))
    except ModelArtifactsUnavailable as error:
        return Response({"detail": str(error)}, status=503)
