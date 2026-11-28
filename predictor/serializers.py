import math

from rest_framework import serializers

from .ml_service import MODEL_FILES


class PredictionSerializer(serializers.Serializer):

    model = serializers.ChoiceField(
        choices=list(MODEL_FILES), default="Linear Regression",
    )
    age = serializers.IntegerField(min_value=1)
    sex = serializers.ChoiceField(
        choices=["male", "female"]
    )
    bmi = serializers.FloatField(min_value=0)
    children = serializers.IntegerField(min_value=0)
    smoker = serializers.ChoiceField(
        choices=["yes", "no"]
    )
    region = serializers.ChoiceField(
        choices=[
            "southwest",
            "southeast",
            "northwest",
            "northeast"
        ]
    )

    def validate_bmi(self, value):
        if not math.isfinite(value):
            raise serializers.ValidationError("Enter a finite BMI value.")
        return value
