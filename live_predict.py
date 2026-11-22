from pathlib import Path

import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_features import landmarks_to_features

root = Path(__file__).resolve().parent

# Includes the fitted scaler and SVM classifier.
model = joblib.load(root / "models" / "rps_svm.joblib")

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(root / "models" / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

camera = cv2.VideoCapture(0)

try:
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Try camera index 1.")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a webcam frame.")
                break

            # Match collection: mirror, then take the central square.
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            size = int(min(height, width) * 0.7)
            x = (width - size) // 2
            y = (height - size) // 2

            frame = frame[y:y + size, x:x + size].copy()

            # OpenCV uses BGR; MediaPipe expects RGB.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )
            result = detector.detect(image)

            label = "No hand detected"
            color = (0, 0, 255)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]

                try:
                    features = landmarks_to_features(landmarks)
                    prediction = model.predict(features.reshape(1, -1))[0]
                    label = str(prediction).upper()
                    color = (0, 255, 0)
                except ValueError:
                    label = "Hand normalization failed"

                height, width = frame.shape[:2]
                for point in landmarks:
                    x = int(point.x * width)
                    y = int(point.y * height)
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            cv2.putText(
                frame, label, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2,
            )
            cv2.putText(
                frame, "Press Q to quit", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
            )

            cv2.imshow("Rock Paper Scissors", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    camera.release()
    cv2.destroyAllWindows()