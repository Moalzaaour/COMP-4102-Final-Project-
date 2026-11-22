from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

root = Path(__file__).resolve().parent
classes = ["rock", "paper", "scissors"]

# Load features and their matching labels.
with np.load(root / "data" / "train" / "features.npz") as data:
    X = data["X"]
    y = data["y"]
    image_paths = data["image_paths"]

if X.ndim != 2 or X.shape[1] != 63:
    raise ValueError(f"Expected 63 features per image, got {X.shape}.")

if not np.isfinite(X).all():
    raise ValueError("Features contain invalid numeric values.")

if set(y.tolist()) != set(classes):
    raise ValueError("The dataset must contain all three classes.")

# Split indices so we can also record which images were held out.
train_indices, val_indices = train_test_split(
    np.arange(len(y)),
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Training examples:", len(train_indices))
print("Validation examples:", len(val_indices))

# Scaling is fitted only on the training split to avoid data leakage.
model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
    ),
)

model.fit(X[train_indices], y[train_indices])
predictions = model.predict(X[val_indices])

print(f"\nAccuracy: {accuracy_score(y[val_indices], predictions):.2%}")
print(
    "Balanced accuracy:",
    f"{balanced_accuracy_score(y[val_indices], predictions):.2%}",
)

print("\nPer-class results:")
print(
    classification_report(
        y[val_indices],
        predictions,
        labels=classes,
        digits=3,
        zero_division=0,
    )
)

print("Confusion matrix — rows: actual, columns: predicted")
print("Class order:", classes)
print(confusion_matrix(y[val_indices], predictions, labels=classes))

# Save the complete pipeline, including its fitted scaler.
model_dir = root / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "rps_svm.joblib"
joblib.dump(model, model_path)

# Record the split for reproducibility.
np.savez_compressed(
    model_dir / "rps_training_split.npz",
    train_paths=image_paths[train_indices],
    validation_paths=image_paths[val_indices],
)

print("\nModel saved to:", model_path)