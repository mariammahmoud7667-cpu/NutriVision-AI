"""
NutriVision AI - Nutrition Pipeline

Integrates food classification with
nutrition estimation.
"""

from pathlib import Path
from PIL import Image

from predict import (
    load_models,
    predict_food,
    get_top_predictions
)

from calorie_estimation import estimate_nutrition


def analyze_food(image, loaded_models):

    prediction = predict_food(image, loaded_models)

    top_predictions = get_top_predictions(
        prediction, k=3
    )

    return {
        "predicted_class": prediction["food_class"],
        "confidence": prediction["confidence"],
        "top_predictions": top_predictions
    }


def calculate_nutrition(food_class, weight_grams):

    return estimate_nutrition(
        food_class,
        weight_grams
    )


# Test the integrated pipeline
if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    image_path = project_dir / "test_images" / "pizza.jpg"

    models = load_models()

    with Image.open(image_path) as image:

        analysis = analyze_food(image, models)

    print("\nFOOD ANALYSIS RESULTS")

    print("Predicted food:", analysis["predicted_class"])
    print("Confidence:", f"{analysis['confidence']:.2%}")

    print("\nTop 3 Predictions:")

    for item in analysis["top_predictions"]:

        print(
            f"{item['food_name']}: "
            f"{item['confidence']:.2%}"
        )

    # User confirmation
    confirmed_class = input(
        "\nEnter confirmed food class: "
    ).strip().lower().replace(" ", "_")

    # User-provided portion weight
    weight = float(input("Enter weight in grams: "))

    nutrition = calculate_nutrition(
        confirmed_class,
        weight
    )

    print("\nNUTRITION ESTIMATION RESULTS")

    for key, value in nutrition.items():

        print(f"{key}: {value}")

        