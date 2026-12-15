from pathlib import Path
import tensorflow as tf
import numpy as np
import gc

project_dir = Path(__file__).resolve().parent
models_dir = project_dir / "models"

print("TensorFlow Version:", tf.__version__)

model_specs = {
    "Baseline CNN": ("best_cnn.keras", 224),
    "EfficientNetB0": ("best_efficientnetb0.keras", 224),
    "EfficientNetB3": ("best_efficientnetb3.keras", 300),
    "ResNet50": ("best_resnet50.keras", 224)
}

passed = 0

for name, (filename, size) in model_specs.items():

    print("\n" + "=" * 50)
    print("Testing:", name)

    try:
        model = tf.keras.models.load_model(
            models_dir / filename,
            compile=False
        )

        print("Model loaded successfully")
        print("Input Shape:", model.input_shape)
        print("Output Shape:", model.output_shape)
        print("Parameters:", model.count_params())

        # Create a test image
        test_image = np.random.uniform(
            0, 255, (1, size, size, 3)
        ).astype(np.float32)

        # Test model inference
        prediction = model.predict(
            test_image, verbose=0
        )

        assert prediction.shape == (1, 10)
        assert np.all(np.isfinite(prediction))
        assert np.all(prediction >= 0)
        assert np.allclose(prediction.sum(), 1, atol=1e-5)

        print("Prediction Shape:", prediction.shape)
        print("Probability Sum:", prediction.sum())
        print("Status: PASSED")

        passed += 1

    except Exception as error:
        print("Status: FAILED")
        print("Error:", error)

    finally:
        model = None
        tf.keras.backend.clear_session()
        gc.collect()

print("\n" + "=" * 50)
print(f"Models passed: {passed}/4")

if passed == 4:
    print("LOCAL MODEL VERIFICATION COMPLETED")
else:
    print("Some models require troubleshooting")