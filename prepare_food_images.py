from pathlib import Path
from PIL import Image, ImageOps

# Source and destination folders
source = Path("data/10_food_classes/train")
destination = Path("assets/images")

destination.mkdir(parents=True, exist_ok=True)

# Prepare one image for each food category
for folder in sorted(source.iterdir()):

    if folder.is_dir():

        files = [
            p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]

        if files:

            with Image.open(files[0]) as img:

                img = ImageOps.fit(
                    img.convert("RGB"),
                    (600, 400)
                )

                img.save(
                    destination / f"{folder.name}.jpg"
                )

            print(f"{folder.name} - Done")

print("\nFood images prepared successfully!")