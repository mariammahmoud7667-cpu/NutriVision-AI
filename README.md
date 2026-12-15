# NutriVision AI

Food recognition and nutrition estimation using deep learning.

NutriVision AI identifies one of 10 food categories from an uploaded image and estimates calories, protein, carbohydrates and fat using reference nutrition data and a user-provided portion weight. Developed as an academic AI project at the Arab Academy for Science, Technology and Maritime Transport (AAST).

## Features

- Food image recognition and top-three predictions with model confidence.
- User confirmation of the food category and adjustable portion weight.
- Estimated nutrition breakdown and macronutrient energy visualization.
- Session-based meal history with CSV export.
- Searchable food library and model evaluation dashboard.

## Dataset

A 10-class subset of Food-101 was cleaned, checked for duplicates and split using stratified sampling.

| Split | Images |
|---|---:|
| Training | 5,339 |
| Validation | 1,144 |
| Testing | 1,145 |
| Total | 7,628 |

Classes: chicken curry, chicken wings, fried rice, grilled salmon, hamburger, ice cream, pizza, ramen, steak and sushi.

Dataset source: [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/).

## Method and Results

A custom CNN was trained as a baseline. EfficientNetB0, EfficientNetB3 and ResNet50 were trained using transfer learning, feature extraction and fine-tuning. The final system combines their probabilities using weighted soft voting:

- EfficientNetB0: 30%
- EfficientNetB3: 40%
- ResNet50: 30%

Ensemble weights were selected on the validation set and kept fixed for final test evaluation.

| Model | Test accuracy |
|---|---:|
| Baseline CNN | 53.54% |
| EfficientNetB0 | 88.73% |
| EfficientNetB3 | 91.09% |
| ResNet50 | 86.11% |
| **Weighted ensemble** | **91.53%** |

The ensemble achieved a macro F1-score of **90.76%**, macro ROC-AUC of **0.9936**, and correctly classified **1,048 of 1,145** held-out test images.

## Nutrition Estimation

After confirming the food category, the user enters its weight in grams. Each nutrition estimate is calculated as:

`Estimated value = reference value per 100 g × portion weight (g) / 100`

Reference foods and source URLs are recorded in `data/nutrition/food_nutrition.csv`. Nutrition estimates are separate from the image classification model.

## Project Structure

```text
NutriVision-AI/
├── app.py
├── assets/             # CSS and interface images
├── src/                # Prediction and nutrition modules
├── notebooks/          # Data preparation, training and evaluation
├── models/             # Saved models and ensemble configuration
├── data/nutrition/     # Reference nutrition table
├── results/            # Evaluation metrics and figures
├── requirements.txt
└── README.md
```

## Run Locally (Windows)

Use Python 3.12. Install Git LFS if the model files are stored using LFS, and run `git lfs pull` after cloning to obtain their contents.

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL displayed in the terminal. The application requires the ensemble configuration and three final model files in `models/`, the nutrition CSV, and the interface assets. The raw training images are not needed for inference; to reproduce training, obtain the dataset and configure the notebook paths for your machine.

## Technologies

Python, TensorFlow/Keras, NumPy, Pandas, Scikit-learn, Pillow, Plotly, Streamlit, CSS, Google Colab and VS Code.

## Limitations

- Classification is restricted to the 10 supported categories; confidence is not a guarantee of correctness.
- Portion weight is entered manually and nutritional estimates vary by recipe and preparation.
- Inference may be slow on CPU-only or resource-constrained machines.
- Meal history is session-based; export the CSV to retain a copy.

This is an educational prototype, not a clinical nutrition tool.
