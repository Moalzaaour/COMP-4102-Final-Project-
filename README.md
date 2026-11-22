# Rock/Paper/Scissors Hand Gesture Recognition

A COMP 4102 Computer Vision final project that recognizes **rock**, **paper**, and **scissors** from a webcam. The system uses a pretrained MediaPipe Hand Landmarker to extract hand coordinates and a SVM to classify the gesture.


## How it works

1. Capture a webcam frame, mirror it, and crop a centered square whose side is 70% of the shorter frame dimension.
2. Convert the cropped image from OpenCV's BGR format to RGB.
3. Use MediaPipe to detect one hand and estimate 21 landmarks, each with x, y, and z coordinates.
4. Subtract the wrist coordinates from every landmark and divide by the distance between the wrist and landmark 9 (the middle-finger base).
5. Flatten the normalized landmarks into a 63 value feature vector.
6. Pass the vector through the saved StandardScaler and SVM pipeline to predict the gesture.

The SVM uses an RBF kernel, `C=1.0`, and balanced class weights. The scaler is fitted on the training split only. MediaPipe is pretrained. This project trains the gesture classifier, not the landmark detector.

## Installation

### Requirements

- Git and access to this repository.
- Python 3.12, recommended to match the development environment.
- A webcam and a desktop session capable of displaying OpenCV windows.
- Camera permissions enabled for the application running Python.

### 1. Clone the repository

```bash
git clone https://github.com/Moalzaaour/COMP-4102-Final-Project-.git
cd COMP-4102-Final-Project-
```

### 2. Create and activate a virtual environment

**Linux / macOS:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

install python first if you need to!!

```bash
sudo apt install python3.12-venv
```

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use `.\.venv\Scripts\python.exe` in place of `python` in the commands below without activating the environment.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


## Run the webcam demo

From the project folder, with your environment active:

```bash
python live_predict.py
```

## File breakdown

| File | Purpose |
| --- | --- |
| `collect_data.py` | Captures labeled, mirrored webcam pictures. Supports training/test selection and a perclass session target. |
| `hand_features.py` | Implements `landmarks_to_features()`: wrist centering, hand size normalization, and flattening to 63 features. Rejects a near zero normalization distance. |
| `check_landmarks.py` | Debugging script that loads the first JPG in `data/train/paper`, prints landmark/feature information, and displays landmark dots. Requires local training pictures. |
| `extract_features.py` | Runs landmark detection on training JPGs, saves usable features and labels, and records failed extractions. |
| `train_model.py` | Creates a stratified 80/20 split, fits the scaler/SVM pipeline, prints validation metrics, and saves the model and split paths. |
| `live_predict.py` | Runs the trained pipeline on the live webcam using the same mirror/crop preprocessing as collection. |
| `evaluate_model.py` | Evaluates the saved model on local test JPGs without retraining, including detection/feature failures in overall success. |
| `models/hand_landmarker.task` | Pretrained MediaPipe Hand Landmarker asset used during extraction, evaluation, and live inference. |
| `models/rps_svm.joblib` | Saved pipeline containing both the fitted StandardScaler and SVM classifier. |
| `models/rps_training_split.npz` | Source image paths identifying the training and validation split. Contains no image pixels. |
| `requirements.txt` | Python dependency versions recorded from the development environment. |
| `results/test_summary.txt` | Summary metrics and confusion matrix from the latest saved evaluation. |
| `results/test_predictions.csv` | Perimage path, actual class, predicted class, status, and failure reason where applicable. |
| `.gitignore` | Excludes local data, the virtual environment, Python caches, and `.env` from Git tracking. |


## Collect your own data

For training pictures:

```bash
python collect_data.py --split train --target 150
```

For a separate test session:

```bash
python collect_data.py --split test --target 50
```

| Key | Action |
| --- | --- |
| **1** | Select rock and pause recording. |
| **2** | Select paper and pause recording. |
| **3** | Select scissors and pause recording. |
| **Space** | Start or pause recording for the selected class. |
| **Q** | Stop collection and close the window. |

## Evaluate on your own test session

The included model can be tested using newly collected test images without access to the original training pictures:

```bash
python collect_data.py --split test --target 50
python evaluate_model.py
```

Before evaluation, copy or rename the existing files in `results/` if you want to preserve them. The script overwrites `results/test_summary.txt` and `results/test_predictions.csv`.

Ensure `data/test` contains only the sessions you intend to evaluate together. If you want separate participant/session results, archive previous pictures outside `data/test` before collecting the next session, and preserve each result pair separately.


## Version 1 End!!
