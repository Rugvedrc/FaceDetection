# FaceAttend: Face Recognition Attendance System (Flask, OpenCV)

<!-- overview -->
**An attendance system that recognises registered people from a webcam.** It uses OpenCV YuNet for face detection, SFace for recognition, CLAHE for lighting correction, and Flask with SQLite. Attendance can be exported.

## Features

- Webcam registration using several face samples
- Live recognition with multi-frame voting
- Present/Late status and duplicate-marking cooldown
- Student management, attendance records and export
- Runs locally; models download on first use

## Tech stack

Python, Flask, Flask-SQLAlchemy, SQLite, OpenCV (YuNet and SFace), NumPy, pandas

## Setup

<!-- /overview -->

## First-Time Setup (run once)

```powershell
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
.\venv\Scripts\Activate.ps1

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

> **Models auto-download on first `/register` or `/live` use (~37 MB, one-time)**

---

## Every Time After That

```powershell
.\venv\Scripts\Activate.ps1
python app.py
```

App runs at → **http://127.0.0.1:5000**

---

## Accuracy Estimates (SFace + CLAHE pipeline)

> Rough expectations, not results from a published benchmark.

| Condition | Approx Accuracy |
|---|---|
| Good lighting, frontal face | **97–99%** |
| Mild lighting change (indoor vs outdoor) | **92–95%** |
| Low light / dim room | **85–90%** *(CLAHE helps here)* |
| Side angle (up to ~25°) | **88–93%** |
| Side angle (25°–45°) | **70–80%** |
| Glasses on (registered without) | **75–85%** |
| Glasses on (registered with) | **92–96%** |
| Partial face / occluded | **50–70%** |
| Mask covering nose+mouth | **< 40%** *(not designed for this)* |
| Different day, same conditions | **94–97%** |

### Tips to maximize accuracy
- Register with **glasses if you wear them daily**
- Register in **the same room / lighting** where attendance will be taken
- The 3-frame vote filter eliminates almost all false positives
- Keep face **within 0.5–1.5 m** of the camera

## FAQ

### Which face recognition model does it use?

OpenCV SFace, with YuNet for detection.

### Does it need a GPU or cloud API?

No. It runs locally through OpenCV.

### Is face data sensitive?

Yes. Get consent and never commit registered faces or embeddings.

## Author

Built by **[Rugved Rajesh Chandekar](https://rugved.me/)** ([@Rugvedrc](https://github.com/Rugvedrc)), AI/ML and backend engineer in Bengaluru, India.

[Website](https://rugved.me/) · [LinkedIn](https://linkedin.com/in/rugvedchandekar) · [Google Scholar](https://scholar.google.co.in/citations?user=ujRXbHoAAAAJ&hl=en) · [ORCID](https://orcid.org/0009-0009-4584-0541)
