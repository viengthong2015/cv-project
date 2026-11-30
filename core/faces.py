"""Face detection (YuNet) and face recognition (SFace) - Topic 16.

YuNet (cv2.FaceDetectorYN) returns one row of 15 numbers per face:
    [x, y, w, h, right_eye(x, y), left_eye(x, y), nose(x, y),
     right_mouth(x, y), left_mouth(x, y), confidence]
SFace (cv2.FaceRecognizerSF) aligns the face with the 5 landmarks to 112x112
and turns it into a 128-number embedding. Two faces are compared with the
cosine similarity of their embeddings.
"""
from __future__ import annotations

import shutil
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

try:  # hide OpenCV's informational DNN warnings in the console
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:  # pragma: no cover - very old OpenCV builds
    pass

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
             "face_recognition_sface_2021dec.onnx")
MODEL_URLS = {YUNET_FILE: YUNET_URL, SFACE_FILE: SFACE_URL}
MIN_MODEL_BYTES = 100_000   # a Git LFS pointer is ~130 bytes; the real models are 0.2 MB and 39 MB

SFACE_COSINE_THRESHOLD = 0.363          # recommended by the SFace authors / OpenCV Zoo
DEFAULT_ACCEPT_PCT = 36                 # = round(0.363 * 100)
DEFAULT_POSSIBLE_PCT = 28
PRESETS: dict[str, tuple[int, int]] = {  # name -> (accepted %, possible %)
    "strict": (45, 36),
    "balanced": (DEFAULT_ACCEPT_PCT, DEFAULT_POSSIBLE_PCT),
    "loose": (30, 22),
}
DETECTION_SCORE = 0.7                   # YuNet confidence threshold

# BGR colors used when drawing on images (match the app theme)
BOX_COLOR = (40, 170, 240)              # amber: detected face
STATUS_COLORS = {"accepted": (90, 142, 30), "review": (13, 115, 217), "rejected": (162, 144, 138)}

_DETECT_LOCK = threading.Lock()         # the cached detector is shared between reruns
_DOWNLOAD_LOCK = threading.Lock()       # two browser sessions must not download into the same file


def missing_models(models_dir: Path = MODELS_DIR) -> list[str]:
    """Return the names of the model files that are not found in `models_dir`."""
    return [f for f in (YUNET_FILE, SFACE_FILE) if not (Path(models_dir) / f).is_file()]


def download_models(models_dir: Path = MODELS_DIR, timeout: float = 120) -> list[str]:
    """Download the missing ONNX models from the OpenCV Zoo and return the files still missing.

    Needed on Streamlit Community Cloud: models/*.onnx are not in the Git repository.
    Each file is written to '<name>.part' first, so a broken download never looks like a model.
    """
    models_dir = Path(models_dir)
    with _DOWNLOAD_LOCK:
        for name in missing_models(models_dir):
            part = models_dir / f"{name}.part"
            try:
                models_dir.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(MODEL_URLS[name], timeout=timeout) as resp, open(part, "wb") as out:
                    shutil.copyfileobj(resp, out)
                if part.stat().st_size < MIN_MODEL_BYTES:
                    raise ValueError(f"{name}: download too small (not the real model)")
                part.replace(models_dir / name)
            except (OSError, ValueError):            # no network, HTTP error, timeout, LFS pointer
                part.unlink(missing_ok=True)
    return missing_models(models_dir)


def create_detector(models_dir: Path = MODELS_DIR, score_threshold: float = DETECTION_SCORE,
                    nms_threshold: float = 0.3) -> cv2.FaceDetectorYN:
    """Create a YuNet face detector (the input size is set per image in detect_faces)."""
    return cv2.FaceDetectorYN.create(str(Path(models_dir) / YUNET_FILE), "", (320, 320),
                                     score_threshold, nms_threshold, 5000)


def create_recognizer(models_dir: Path = MODELS_DIR) -> cv2.FaceRecognizerSF:
    """Create an SFace face recognizer."""
    return cv2.FaceRecognizerSF.create(str(Path(models_dir) / SFACE_FILE), "")


@st.cache_resource(show_spinner=False)
def get_detector() -> cv2.FaceDetectorYN:
    """YuNet detector, loaded once per app process."""
    return create_detector()


@st.cache_resource(show_spinner=False)
def get_recognizer() -> cv2.FaceRecognizerSF:
    """SFace recognizer, loaded once per app process."""
    return create_recognizer()


def sort_left_to_right(faces: np.ndarray) -> np.ndarray:
    """Order face rows by their x coordinate so face #1 is the left-most face."""
    if len(faces) == 0:
        return faces
    return faces[np.argsort(faces[:, 0], kind="stable")]


def detect_faces(detector: cv2.FaceDetectorYN, img: np.ndarray, min_face_size: int = 0,
                 max_side: int = 1280) -> np.ndarray:
    """Detect faces with YuNet. Returns an (N, 15) float32 array in the input image's coordinates.

    Large images are shrunk to `max_side` for speed (0 = never shrink) and the boxes and
    landmarks are scaled back. Faces smaller than `min_face_size` pixels are dropped.
    """
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w)) if max_side else 1.0
    work = img if scale == 1.0 else cv2.resize(
        img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    if work.ndim == 2:
        work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
    with _DETECT_LOCK:
        detector.setInputSize((work.shape[1], work.shape[0]))
        _, faces = detector.detect(work)
    if faces is None or len(faces) == 0:
        return np.zeros((0, 15), np.float32)
    faces = faces.astype(np.float32).copy()
    if scale != 1.0:
        faces[:, :14] /= scale
    if min_face_size > 0:
        faces = faces[np.minimum(faces[:, 2], faces[:, 3]) >= min_face_size]
    return sort_left_to_right(faces)


def align_face(recognizer: cv2.FaceRecognizerSF, img: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    """Rotate/scale the face so the eyes are level and crop it to 112x112 (SFace input)."""
    return recognizer.alignCrop(img, np.asarray(face_row, np.float32).reshape(1, -1)[:, :15])


def face_embedding(recognizer: cv2.FaceRecognizerSF, aligned: np.ndarray) -> np.ndarray:
    """Return the L2-normalized 128-number SFace embedding of an aligned face."""
    emb = recognizer.feature(aligned).reshape(-1).astype(np.float32)
    n = float(np.linalg.norm(emb))
    return emb / n if n > 0 else emb


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """cos(theta) = (a . b) / (|a| |b|); 0.0 if either vector is all zeros."""
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def best_match(refs: np.ndarray, emb: np.ndarray) -> tuple[float, int]:
    """Compare a face with every reference photo of a person and keep the best one.

    refs: (K, 128) embeddings of the reference photos (one (128,) vector also works).
    Returns (highest cosine similarity, 0-based index of that reference photo).
    """
    m = np.atleast_2d(np.asarray(refs, np.float64))
    e = np.asarray(emb, np.float64).ravel()
    norms = np.linalg.norm(m, axis=1) * np.linalg.norm(e)
    if m.shape[0] == 0 or not np.any(norms > 0):
        return 0.0, 0
    sims = np.divide(m @ e, norms, out=np.zeros(m.shape[0]), where=norms > 0)
    idx = int(np.argmax(sims))
    return float(sims[idx]), idx


def to_percent(similarity: float) -> float:
    """Match % shown in the app = cosine similarity x 100, clipped to 0..100.

    This is a similarity score, NOT the probability that it is the same person.
    """
    return float(np.clip(similarity * 100.0, 0.0, 100.0))


def match_status(pct: float, accept_pct: float, possible_pct: float) -> str:
    """'accepted' if pct >= accept, 'review' if pct >= possible, otherwise 'rejected'."""
    if pct >= accept_pct:
        return "accepted"
    if pct >= possible_pct:
        return "review"
    return "rejected"


def enforce_order(accept_pct: float, possible_pct: float) -> tuple[float, float]:
    """Possible match % can never be higher than Accepted match %."""
    return accept_pct, min(possible_pct, accept_pct)


def crop_face(img: np.ndarray, face_row: np.ndarray, margin: float = 0.15) -> np.ndarray:
    """Crop the face box (plus a margin) and clip it to the image borders."""
    x, y, w, h = (float(v) for v in face_row[:4])
    mx, my = w * margin, h * margin
    H, W = img.shape[:2]
    x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
    x1, y1 = int(min(W, x + w + mx)), int(min(H, y + h + my))
    if x1 <= x0 or y1 <= y0:
        return img[0:1, 0:1].copy()
    return img[y0:y1, x0:x1].copy()


def crop_square(img: np.ndarray, face_row: np.ndarray, scale: float = 3.0) -> tuple[np.ndarray, tuple[int, int]]:
    """Square crop around a face (side = scale x the larger face side, at most the image size).

    The square is moved, not cut, at the image border, so every crop has the same shape - evidence cards
    line up. Returns (crop, (x0, y0) of the crop in the image).
    """
    x, y, w, h = (float(v) for v in face_row[:4])
    H, W = img.shape[:2]
    side = int(round(min(max(w, h) * scale, H, W)))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    return img[y0:y0 + side, x0:x0 + side].copy(), (x0, y0)


def draw_face_boxes(img: np.ndarray, faces: np.ndarray, colors: list[tuple[int, int, int]] | None = None,
                    labels: list[str] | None = None, landmarks: bool = True) -> np.ndarray:
    """Draw numbered boxes (digits only - OpenCV cannot render Lao) on a copy of the image."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    thick = max(2, round(max(out.shape[:2]) / 400))
    font_scale = max(0.6, max(out.shape[:2]) / 900)
    for i, row in enumerate(faces):
        color = colors[i] if colors else BOX_COLOR
        x, y, w, h = (int(round(v)) for v in row[:4])
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick, cv2.LINE_AA)
        if landmarks and len(row) >= 14:
            for k in range(5):
                cv2.circle(out, (int(row[4 + 2 * k]), int(row[5 + 2 * k])), thick + 1, (60, 220, 255), -1)
        label = str(labels[i]) if labels else str(i + 1)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = y - 6 if y - th - 10 > 0 else y + h + th + 8
        cv2.rectangle(out, (x, ty - th - 6), (x + tw + 10, ty + base), color, -1)
        cv2.putText(out, label, (x + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thick, cv2.LINE_AA)
    return out
