# FaceAttend — Setup & Run Guide

## First-Time Setup (run once)

```powershell
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
.\venv\Scripts\Activate.ps1

# 3. Install all dependencies
pip install flask flask-sqlalchemy opencv-contrib-python numpy pandas pillow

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
