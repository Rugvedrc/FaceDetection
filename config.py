import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'face-attendance-prod-secret-2024')
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{os.path.join(BASE_DIR, 'attendance.db')}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    FACES_DIR  = os.path.join(BASE_DIR, 'data', 'faces')
    EXPORTS_DIR = os.path.join(BASE_DIR, 'data', 'exports')

    # YuNet face detector
    DETECTION_SCORE_THRESHOLD = 0.85
    DETECTION_NMS_THRESHOLD   = 0.3
    DETECTION_TOP_K           = 5000

    # SFace recognizer — cosine similarity; ≥ threshold = same person
    RECOGNITION_THRESHOLD = 0.363

    # Seconds before re-marking same student
    ATTENDANCE_COOLDOWN = 30

    # Capture settings for registration
    REGISTER_FRAME_COUNT = 5      # how many good frames we need
    LATE_CUTOFF_HOUR    = 9       # after 09:00 => "Late"
