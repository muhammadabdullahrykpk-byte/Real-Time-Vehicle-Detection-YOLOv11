Real-Time Vehicle Detection using YOLOv11

A real-time vehicle detection system and web application built using **YOLOv11**, **OpenCV**, and **Flask** to detect and classify vehicles in traffic videos with bounding boxes and confidence scores.

Overview & Features
- Detects vehicle types in recorded or live video footage.
- Renders bounding boxes, class labels, and confidence scores on each frame.
- Includes a Flask web app (`app.py`) along with training and testing scripts/notebooks (`extracted_training.py`, `extracted_testing.py`, `Yolov11_training.ipynb`, `Yolov11_testing.ipynb`).
- Project report and presentation slides are included in the repository.

Installation & Setup Guide

Prerequisites
- Python 3.x installed on your system
- Trained weights file (`best.pt`) present in the project folder

Step 1: Clone or Download the Repository
Download and extract the project files into a folder, or clone via Git:
```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>

Step 2: Create and Activate Virtual Environment (Windows)
Bash
python -m venv venv
venv\Scripts\activate
Step 3: Install Required Packages
Bash
pip install opencv-python ultralytics flask supervision
Step 4: Run the Application
Make sure your virtual environment is activated, then start the Flask server:

Bash
python app.py
Open your browser and visit:

Plaintext
[http://127.0.0.1:5000](http://127.0.0.1:5000)
Project Details
Course / Semester: 7th Semester

Department: Department of Cyber Security

Institution: Khawaja Fareed University of Engineering and Information Technology (KFUEIT)

Supervisor: Mr. Emran Bilal

Group Members
Muhammad Abdullah Qasim — CSEC231102069

Kashif Ghaffar — CSEC231102077

Amna Jamshad — CSEC231102063

Hifza Shoukat — CSEC231102101

Author & Signature
Name: Muhammad Abdullah Qasim

Registration No: CSEC231102069

Signature: — Muhammad Abdullah Qasim


---

3. Code Files Mein Naam / Signature Kaise Add Karein?
Agar teacher code ke andar bhi signature chahein, to `app.py` (ya `extracted_testing.py`) ki sab se upar ya sab se neeche yeh comment lines add kar dein:

```python
Project: Real-Time Vehicle Detection using YOLOv11
Student: Muhammad Abdullah Qasim (Reg No: CSEC231102069)
Department: Cyber Security | 7th Semester | KFUEIT
Signature: Muhammad Abdullah Qasim