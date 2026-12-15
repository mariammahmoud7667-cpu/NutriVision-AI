from pathlib import Path
import shutil
from datetime import datetime

# Source folder downloaded from Google Drive
source_dir = Path(
    r"C:\Users\asus\Downloads\models-20261212T211033Z-1-001\models"
)

# Main project folder
project_dir = Path(__file__).resolve().parent

# Verify source folder
if not source_dir.is_dir():
    raise FileNotFoundError(source_dir)

# Create destination folders
models_dir = project_dir / "models"
checkpoints_dir = models_dir / "checkpoints"

results_dir = project_dir / "results"
figures_dir = results_dir / "figures"
metrics_dir = results_dir / "metrics"
logs_dir = results_dir / "logs"
predictions_dir = results_dir / "predictions"

backup_dir = project_dir / "backup" / datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

folders = [
    models_dir,
    checkpoints_dir,
    figures_dir,
    metrics_dir,
    logs_dir,
    predictions_dir
]

for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)

# Final trained models
final_models = {
    "best_cnn.keras",
    "best_efficientnetb0.keras",
    "best_efficientnetb3.keras",
    "best_resnet50.keras"
}

required_files = final_models | {
    "ensemble_config.json",
    "final_evaluation_results.json"
}

# Verify required files before copying
for name in required_files:
    if not (source_dir / name).is_file():
        raise FileNotFoundError(name)

copied = 0

# Organize files
for file in source_dir.iterdir():

    if not file.is_file():
        continue

    name = file.name
    extension = file.suffix.lower()

    if name in final_models:
        destination = models_dir

    elif name == "ensemble_config.json":
        destination = models_dir

    elif extension == ".keras":
        destination = checkpoints_dir

    elif extension == ".png":
        destination = figures_dir

    elif extension == ".npz":
        destination = predictions_dir

    elif "log" in name and extension == ".csv":
        destination = logs_dir

    elif extension in [".csv", ".json"]:
        destination = metrics_dir

    else:
        print(f"Skipped: {name}")
        continue

    target = destination / name

    # Back up existing files before replacement
    if target.exists():
        backup_target = (
            backup_dir / target.relative_to(project_dir)
        )

        backup_target.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(target, backup_target)

    shutil.copy2(file, target)

    copied += 1

    print(f"Copied: {name} -> {destination.name}")

# Final summary
print("\n" + "=" * 50)
print("PROJECT ORGANIZATION COMPLETED")
print("=" * 50)

print(f"Total copied files: {copied}")

print("\nFinal models verification:")

for name in sorted(final_models):
    print(f"{name}: {(models_dir / name).exists()}")

print("\nSource files remain unchanged.")
print("Existing replaced files were backed up.")