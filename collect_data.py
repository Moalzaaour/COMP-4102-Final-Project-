from pathlib import Path
import time
import cv2
import argparse

# Save images beside this script.
parser = argparse.ArgumentParser()
parser.add_argument(
    "--split", choices=["train", "test"], default="train"
)
parser.add_argument("--target", type=int, default=50)
args = parser.parse_args()

if args.target < 1:
    parser.error("--target must be at least 1.")

data_dir = Path(__file__).resolve().parent / "data" / args.split
labels = {"1": "rock", "2": "paper", "3": "scissors"}

for label in labels.values():
    (data_dir / label).mkdir(parents=True, exist_ok=True)

camera = cv2.VideoCapture(0)
label = "rock"
recording = False
last_saved = 0
session = time.time_ns()
counts = {name: 0 for name in labels.values()}
target = args.target

try:
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam.")

    while True:
        success, frame = camera.read()
        if not success:
            print("Could not read from the webcam.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        # A centred square defines the image given to both methods.
        size = int(min(height, width) * 0.7)
        x = (width - size) // 2
        y = (height - size) // 2
        crop = frame[y:y + size, x:x + size].copy()

        now = time.monotonic()

        # Save twice per second while recording.
        if recording and now - last_saved >= 0.5:
            filename = data_dir / label / (
                f"{session}_{counts[label]:04d}.jpg"
            )

            if not cv2.imwrite(str(filename), crop):
                raise RuntimeError(f"Could not save {filename}")

            counts[label] += 1
            last_saved = now

            if counts[label] >= target:
                recording = False

        # Draw the guide AFTER taking the crop so it is not saved.
        colour = (0, 0, 255) if recording else (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + size, y + size), colour, 2)

        status = "RECORDING" if recording else "PAUSED"
        cv2.putText(
            frame, f"{label}: {counts[label]}/{target} | {status}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2
        )
        cv2.putText(
            frame, "1 Rock | 2 Paper | 3 Scissors | SPACE Start/Stop | Q Quit",
            (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (255, 255, 255), 1
        )
        cv2.imshow(f"Collect {args.split} images", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key in (ord("1"), ord("2"), ord("3")):
            label = labels[chr(key)]
            recording = False
        elif key == ord(" ") and counts[label] < target:
            recording = not recording

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Images saved this session:", counts)