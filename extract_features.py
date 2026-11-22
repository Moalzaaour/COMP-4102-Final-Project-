from pathlib import Path
import csv
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_features import landmarks_to_features

root = Path(__file__).resolve().parent
train_dir = root / "data" / "train"

all_features = []
all_labels = []
image_paths = []
failures = []

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(root / "models" / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

with vision.HandLandmarker.create_from_options(options) as detector:
    for label in ["rock", "paper", "scissors"]:
        images = sorted((train_dir / label).glob("*.jpg"))

        if not images:
            raise RuntimeError(f"No training images found for {label}.")

        successful = 0

        for image_path in images:
            relative_path = image_path.relative_to(root).as_posix()
            image = mp.Image.create_from_file(str(image_path))
            result = detector.detect(image)

            if not result.hand_landmarks:
                failures.append([relative_path, "No hand detected"])
                continue

            try:
                features = landmarks_to_features(
                    result.hand_landmarks[0]
                )
            except ValueError as error:
                failures.append([relative_path, str(error)])
                continue

            all_features.append(features)
            all_labels.append(label)
            image_paths.append(relative_path)
            successful += 1

        print(f"{label}: {successful}/{len(images)} images usable")

# Record failures so they can be inspected and reported.
with (train_dir / "extraction_failures.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(["image_path", "reason"])
    writer.writerows(failures)

if not all_features:
    raise RuntimeError("No usable features were extracted.")

# Save features, matching labels, and source filenames together.
X = np.stack(all_features)
y = np.array(all_labels)

np.savez_compressed(
    train_dir / "features.npz",
    X=X,
    y=y,
    image_paths=np.array(image_paths),
)

print("\nFeature table shape:", X.shape)
print("Labels saved:", len(y))
print("Images skipped:", len(failures))
print("Saved to:", train_dir / "features.npz")