"""
NutriVision AI - Nutrition Estimation Module

Estimates calories and macronutrients based on
reference nutritional values and portion weight.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from numbers import Real


# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Nutrition database path
NUTRITION_PATH = (
    PROJECT_DIR
    / "data"
    / "nutrition"
    / "food_nutrition.csv"
)

# Load nutrition database
nutrition_df = pd.read_csv(NUTRITION_PATH)


def estimate_nutrition(food_class, weight_grams):

    # Validate food class
    if food_class not in nutrition_df["food_class"].values:
        raise ValueError("Unsupported food class.")

    # Validate portion weight
    if (
        isinstance(weight_grams, bool)
        or not isinstance(weight_grams, Real)
        or not np.isfinite(weight_grams)
        or weight_grams <= 0
    ):
        raise ValueError(
            "Weight must be a positive finite number."
        )

    # Retrieve food information
    food = nutrition_df.loc[
        nutrition_df["food_class"] == food_class
    ].iloc[0]

    # Calculate scaling factor
    factor = weight_grams / 100

    return {
        "food_class": food_class,
        "food_name": food["display_name"],
        "weight_grams": float(weight_grams),

        "calories_kcal": round(
            float(food["calories_per_100g"] * factor), 2
        ),

        "protein_g": round(
            float(food["protein_per_100g"] * factor), 2
        ),

        "carbohydrates_g": round(
            float(food["carbs_per_100g"] * factor), 2
        ),

        "fat_g": round(
            float(food["fat_per_100g"] * factor), 2
        ),

        "reference_food": food["reference_food"],
        "source_url": food["source_url"]
    }


def get_supported_foods():
    return nutrition_df["food_class"].tolist()


# Standalone module testing
if __name__ == "__main__":

    result = estimate_nutrition("pizza", 150)

    print("Nutrition module loaded successfully!")

    for key, value in result.items():
        print(f"{key}: {value}")