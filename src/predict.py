"""
NutriVision AI - Optimized Food Prediction
Weighted Ensemble Classification
"""

from pathlib import Path
import json
import time
import numpy as np
import tensorflow as tf
from PIL import Image


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
CONFIG_PATH = MODELS_DIR / "ensemble_config.json"


# ==========================================
# ENSEMBLE CONFIGURATION
# ==========================================

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

CLASS_NAMES = config["class_names"]
MODEL_CONFIG = config["models"]

print("Ensemble configuration loaded successfully!")
print("Supported food classes:", len(CLASS_NAMES))


# ==========================================
# LOAD AI MODELS
# ==========================================

def load_models():

    loaded_models = {}

    for model_name, settings in MODEL_CONFIG.items():

        model_path = MODELS_DIR / settings["filename"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        print(f"Loading {model_name}...", flush=True)

        loaded_models[model_name] = (
            tf.keras.models.load_model(
                model_path,
                compile=False
            )
        )

        print(
            f"{model_name} loaded successfully!",
            flush=True
        )

    print("All ensemble models are ready!")

    return loaded_models


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image, input_size):

    image = image.convert("RGB")

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = tf.image.resize(
        image_array,
        input_size
    )

    image_array = tf.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# OPTIMIZED ENSEMBLE PREDICTION
# ==========================================

def predict_food(image, loaded_models):

    start_total = time.perf_counter()

    final_probabilities = np.zeros(
        len(CLASS_NAMES),
        dtype=np.float64
    )

    individual_predictions = {}
    processed_images = {}
    inference_times = {}

    for model_name, settings in MODEL_CONFIG.items():

        input_size = tuple(settings["input_size"])

        # Avoid repeated preprocessing

        if input_size not in processed_images:

            processed_images[input_size] = (
                preprocess_image(
                    image,
                    input_size
                )
            )

        processed_image = processed_images[input_size]

        model = loaded_models[model_name]

        start_time = time.perf_counter()

        # Direct inference

        output = model(
            processed_image,
            training=False
        )

        probabilities = output.numpy()[0].astype(
            np.float64
        )

        inference_time = (
            time.perf_counter() - start_time
        )

        inference_times[model_name] = inference_time

        print(
            f"{model_name}: "
            f"{inference_time:.2f} seconds",
            flush=True
        )

        # Validate model probabilities

        if (
            probabilities.shape != (len(CLASS_NAMES),)
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or probabilities.sum() <= 0
        ):

            raise ValueError(
                f"Invalid prediction from {model_name}"
            )

        # Normalize probabilities

        probabilities /= probabilities.sum()

        individual_predictions[model_name] = probabilities

        # Weighted soft voting

        final_probabilities += (
            probabilities * settings["weight"]
        )

    # Normalize final prediction

    final_probabilities /= final_probabilities.sum()

    predicted_index = int(
        np.argmax(final_probabilities)
    )

    total_time = time.perf_counter() - start_total

    print("\n" + "=" * 45)
    print("OPTIMIZED PREDICTION RESULTS")
    print("=" * 45)

    print(
        "Predicted Food:",
        CLASS_NAMES[predicted_index]
    )

    print(
        f"Confidence: "
        f"{final_probabilities[predicted_index]:.2%}"
    )

    print(
        f"Total Prediction Time: "
        f"{total_time:.2f} seconds",
        flush=True
    )

    return {

        "food_class":
            CLASS_NAMES[predicted_index],

        "confidence":
            float(final_probabilities[predicted_index]),

        "probabilities":
            final_probabilities,

        "individual_predictions":
            individual_predictions,

        "inference_times":
            inference_times,

        "total_inference_time":
            total_time
    }


# ==========================================
# TOP-K PREDICTIONS
# ==========================================

def get_top_predictions(prediction, k=3):

    probabilities = prediction["probabilities"]

    top_indices = np.argsort(
        probabilities
    )[::-1][:k]

    return [

        {
            "food_class": CLASS_NAMES[index],

            "food_name": CLASS_NAMES[index]
                .replace("_", " ")
                .title(),

            "confidence": float(probabilities[index])
        }

        for index in top_indices
    ]


# ==========================================
# LOCAL TESTING
# ==========================================

if __name__ == "__main__":

    models = load_models()

    test_images_dir = PROJECT_DIR / "test_images"

    if not test_images_dir.exists():

        print("Test images folder not found.")

    else:

        for image_path in sorted(
            test_images_dir.iterdir()
        ):

            if image_path.suffix.lower() not in [
                ".jpg",
                ".jpeg",
                ".png",
                ".webp"
            ]:
                continue

            with Image.open(image_path) as image:

                prediction = predict_food(
                    image,
                    models
                )

            print("\nImage:", image_path.name)

            print(
                "Predicted Class:",
                prediction["food_class"]
            )

            print(
                f"Confidence: "
                f"{prediction['confidence']:.2%}"
            )

            print("\nTop 3 Predictions:")

            for item in get_top_predictions(prediction):

                print(
                    f"{item['food_name']}: "
                    f"{item['confidence']:.2%}"
                )

    print("\nTesting completed successfully!")