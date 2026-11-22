from pathlib import Path
import csv

import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.metrics import classification_report, confusion_matrix

from hand_features import landmarks_to_features

root = Path(__file__).resolve().parent
classes = ["rock", "paper", "scissors"]
test_dir = root / "data" / "test"
results_dir = root / "results"
results_dir.mkdir(exist_ok=True)

model = joblib.load(root / "models" / "rps_svm.joblib")

# Check all folders before starting.
image_lists = {
    label: sorted((test_dir / label).glob("*.jpg"))
    for label in classes
}
for label, paths in image_lists.items():
    if not paths:
        raise RuntimeError(f"No test images found for {label}.")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(root / "models" / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

rows = []
actual = []
predicted = []
stats = {
    label: {"total": 0, "detected": 0, "classified": 0, "correct": 0}
    for label in classes
}

with vision.HandLandmarker.create_from_options(options) as detector:
    for label, paths in image_lists.items():
        for path in paths:
            stats[label]["total"] += 1
            prediction = ""
            status = "no_hand"
            reason = ""

            # Saved test images are already mirrored and cropped.
            image = mp.Image.create_from_file(str(path))
            result = detector.detect(image)

            if result.hand_landmarks:
                stats[label]["detected"] += 1

                try:
                    features = landmarks_to_features(
                        result.hand_landmarks[0]
                    )
                    if not np.isfinite(features).all():
                        raise ValueError("Non-finite features.")
                except ValueError as error:
                    status = "invalid_features"
                    reason = str(error)
                else:
                    prediction = str(
                        model.predict(features.reshape(1, -1))[0]
                    )
                    status = "classified"
                    stats[label]["classified"] += 1
                    stats[label]["correct"] += int(prediction == label)
                    actual.append(label)
                    predicted.append(prediction)

            rows.append([
                path.relative_to(root).as_posix(),
                label,
                prediction,
                status,
                reason,
            ])

total = sum(s["total"] for s in stats.values())
detected = sum(s["detected"] for s in stats.values())
classified = sum(s["classified"] for s in stats.values())
correct = sum(s["correct"] for s in stats.values())

lines = ["TEST RESULTS — saved model, no retraining", ""]

for label, s in stats.items():
    lines.append(
        f"{label}: {s['total']} images, "
        f"{s['detected']} hands detected, "
        f"{s['classified']} classified, "
        f"{s['correct']} correct"
    )

lines += [
    "",
    f"Hand detection rate: {detected}/{total} ({detected / total:.2%})",
    f"Usable feature rate: {classified}/{total} ({classified / total:.2%})",
    f"Overall success: {correct}/{total} ({correct / total:.2%})",
    "Overall success counts detection/feature failures as unsuccessful.",
]

if classified:
    lines += [
        "",
        f"Accuracy on classified images: {correct / classified:.2%}",
        "",
        "Classification report — classified images only:",
        classification_report(
            actual,
            predicted,
            labels=classes,
            digits=3,
            zero_division=0,
        ),
        "Confusion matrix — classified images only:",
        "Rows = actual; columns = predicted",
        f"Class order: {classes}",
        str(confusion_matrix(actual, predicted, labels=classes)),
    ]
else:
    lines.append("\nNo images could be classified.")

summary = "\n".join(lines)
print(summary)

(results_dir / "test_summary.txt").write_text(
    summary, encoding="utf-8"
)

with (results_dir / "test_predictions.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow([
        "image_path", "actual", "predicted", "status", "reason"
    ])
    writer.writerows(rows)

print("\nResults saved in:", results_dir)