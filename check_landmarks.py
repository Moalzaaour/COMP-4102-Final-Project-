from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from hand_features import landmarks_to_features


root = Path(__file__).resolve().parent

images = sorted((root / "data" / "train" / "paper").glob("*.jpg"))
if not images:
    raise RuntimeError("No JPG images found in data/train/paper.")

image_path = images[0]
print("Checking:", image_path.name)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(root / "models" / "hand_landmarker.task")
    ),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
)

with vision.HandLandmarker.create_from_options(options) as detector:
    image = mp.Image.create_from_file(str(image_path))
    result = detector.detect(image)

display = cv2.imread(str(image_path))
height, width = display.shape[:2]

if result.hand_landmarks:
    landmarks = result.hand_landmarks[0]
    print(f"Hand detected: {len(landmarks)} landmarks.")

    wrist = landmarks[0]
    print("Wrist coordinates:", wrist.x, wrist.y, wrist.z)


    features = landmarks_to_features(landmarks)
    print("Feature count:", features.shape)


    for point in landmarks:
        x = int(point.x * width)
        y = int(point.y * height)
        cv2.circle(display, (x, y), 4, (0, 255, 0), -1)
else:
    print("No hand detected in this image.")

cv2.imshow("Hand landmarks - press any key to close", display)
cv2.waitKey(0)
cv2.destroyAllWindows()