TO run the script download the zip file and extract it on your machine

for windows use 
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python
.\.venv\Scripts\python.exe collect_data.py

for macOS or linus use 
python3 -m venv .venv
source .venv/bin/activate
python -m pip install opencv-python
python collect_data.py

The webcam window should open. Controls are 1 = rock, 2 = paper, 3 = scissors, Space = start/pause, Q = quit.

Notes: the script saves the images recorder into a folder called data/ train. since we need new images for the testing part of the project change the following line inside of your collect_data.py

data_dir = Path(__file__).resolve().parent / "data" / "train"

to 

data_dir = Path(__file__).resolve().parent / "data" / "test" / "....."

inside of the .... you can have multiple conditions. for example . you can have one folder called bad lighting/dim lighting
or another folder called good lighting or another folder called clutter. the more conditions the better. 

I dont reccommned taking 150 per gesture per condition so around 20-50 is good. you can press space to start/stop reordering 
