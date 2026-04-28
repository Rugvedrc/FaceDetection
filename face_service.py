"""
Face detection (YuNet) + recognition (SFace) service.
Both models are built into opencv-contrib-python >= 4.5.4 — no extra deps.
Models are auto-downloaded from OpenCV zoo on first run.

Accuracy pipeline:
  1. CLAHE histogram equalization  — normalises uneven lighting
  2. YuNet detection               — sub-pixel face alignment baked in
  3. SFace / ArcFace embedding     — 128-D cosine-space features
  4. L2-normalised average         — robust multi-sample registration
"""
import os, logging, urllib.request
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np

# CLAHE for lighting normalisation (applied to luminance channel only)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model URLs (official OpenCV model zoo)
# ---------------------------------------------------------------------------
YUNET_URL  = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
              "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE_URL  = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
              "face_recognition_sface/face_recognition_sface_2021dec.onnx")


def _download(url: str, dest: Path):
    logger.info("Downloading %s → %s", url, dest)
    urllib.request.urlretrieve(url, dest)
    logger.info("Downloaded %s", dest.name)


def ensure_models(models_dir: str):
    d = Path(models_dir)
    d.mkdir(parents=True, exist_ok=True)
    yunet = d / "face_detection_yunet_2023mar.onnx"
    sface = d / "face_recognition_sface_2021dec.onnx"
    if not yunet.exists():
        _download(YUNET_URL, yunet)
    if not sface.exists():
        _download(SFACE_URL, sface)
    return str(yunet), str(sface)


# ---------------------------------------------------------------------------
# FaceService
# ---------------------------------------------------------------------------
class FaceService:
    def __init__(self, models_dir: str, score_threshold=0.85,
                 nms_threshold=0.3, top_k=5000, recognition_threshold=0.363):

        yunet_path, sface_path = ensure_models(models_dir)

        self.detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (320, 320),
            score_threshold, nms_threshold, top_k
        )
        self.recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
        self.rec_threshold = recognition_threshold

        # In-memory encoding cache: student_id → np.ndarray (1×128)
        self._cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------
    @staticmethod
    def preprocess(frame: np.ndarray) -> np.ndarray:
        """CLAHE on luminance channel to handle uneven / low lighting."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = _clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def face_quality(face: np.ndarray) -> float:
        """Return a quality score 0-1 (size + detection confidence)."""
        w, h  = face[2], face[3]
        conf  = float(face[-1])
        size_score = min(1.0, (w * h) / (150 * 150))   # penalise tiny faces
        return 0.5 * conf + 0.5 * size_score

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return face array shape (N, 15) or empty array."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces if faces is not None else np.array([])

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def encode(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Align + extract 128-D SFace feature vector (on CLAHE frame)."""
        enhanced = self.preprocess(frame)
        aligned  = self.recognizer.alignCrop(enhanced, face)
        return self.recognizer.feature(aligned)          # shape (1, 128)

    def best_face_encoding(self, frame: np.ndarray,
                            min_quality: float = 0.35
                            ) -> Optional[Tuple[np.ndarray, float]]:
        """Detect the best-quality face and return (encoding, detection_score)."""
        faces = self.detect(frame)
        if len(faces) == 0:
            return None
        # rank by quality (size × confidence) not just confidence
        qualities = np.array([self.face_quality(f) for f in faces])
        best_idx  = int(np.argmax(qualities))
        if qualities[best_idx] < min_quality:
            return None                          # face too small / blurry
        best = faces[best_idx]
        return self.encode(frame, best), float(best[-1])

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------
    def match(self, encoding: np.ndarray
              ) -> Optional[Tuple[str, float]]:
        """Compare encoding against cache. Returns (student_id, score) or None."""
        if not self._cache:
            return None
        best_id, best_score = None, -1.0
        for sid, stored in self._cache.items():
            score = float(self.recognizer.match(
                encoding, stored, cv2.FaceRecognizerSF_FR_COSINE))
            if score > best_score:
                best_score, best_id = score, sid
        if best_score >= self.rec_threshold:
            return best_id, best_score
        return None

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------
    def cache_add(self, student_id: str, encoding: np.ndarray):
        self._cache[student_id] = encoding

    def cache_remove(self, student_id: str):
        self._cache.pop(student_id, None)

    def cache_size(self) -> int:
        return len(self._cache)

    # ------------------------------------------------------------------
    # Average encoding from multiple frames (more robust registration)
    # ------------------------------------------------------------------
    @staticmethod
    def average_encoding(encodings: list) -> np.ndarray:
        stacked = np.vstack(encodings)           # (N, 128)
        avg = stacked.mean(axis=0, keepdims=True)
        # L2-normalise so cosine distance still works
        norm = np.linalg.norm(avg)
        return avg / (norm + 1e-8)
