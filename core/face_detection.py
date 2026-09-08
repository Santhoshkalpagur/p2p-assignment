"""
face_detection.py - Face detection & landmarking module.

Supports:
1. MediaPipe Tasks API (FaceLandmarker with face_landmarker.task)
2. Ultralytics YOLO (YOLOv8 person / face detection)
3. OpenCV Fallbacks
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple
import urllib.request
import cv2
import numpy as np

# Try importing MediaPipe Tasks API
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_TASKS_AVAILABLE = True
except ImportError:
    MEDIAPIPE_TASKS_AVAILABLE = False

# Try importing Ultralytics YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "face_landmarker.task")


def ensure_face_landmarker_model(model_path: str = DEFAULT_MODEL_PATH) -> str:
    """Download the face_landmarker.task model file if not present."""
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        try:
            urllib.request.urlretrieve(MODEL_URL, model_path)
        except Exception:
            pass
    return model_path


@dataclass
class DetectedFace:
    """Represents a detected face instance in a single frame."""
    bbox: Tuple[int, int, int, int]          # (x, y, width, height)
    confidence: float
    landmarks: Optional[np.ndarray] = None   # (468, 3) or (N, 2) landmark coordinates


class FaceDetector:
    """Detects faces and extracts landmarks using MediaPipe Tasks API and/or YOLO."""

    def __init__(
        self,
        min_detection_confidence: float = 0.4,
        max_num_faces: int = 4,
        use_yolo: bool = False,
        model_path: Optional[str] = None,
    ):
        self.min_confidence = min_detection_confidence
        self.max_num_faces = max_num_faces
        self.use_yolo = use_yolo
        self.model_path = model_path or DEFAULT_MODEL_PATH

        self.active_backend_name = "Initializing..."
        self._landmarker = None
        self._yolo_model = None
        self._haar_cascade = None

        self._init_detector()

    def _init_detector(self):
        """Initialize MediaPipe Tasks Landmarker or YOLO."""
        # 1. MediaPipe Tasks FaceLandmarker (User's preferred landmarking API)
        if MEDIAPIPE_TASKS_AVAILABLE:
            try:
                actual_path = ensure_face_landmarker_model(self.model_path)
                if os.path.exists(actual_path):
                    base_options = mp_python.BaseOptions(model_asset_path=actual_path)
                    options = mp_vision.FaceLandmarkerOptions(
                        base_options=base_options,
                        output_face_blendshapes=False,
                        output_facial_transformation_matrixes=False,
                        num_faces=self.max_num_faces,
                        min_face_detection_confidence=self.min_confidence,
                        min_face_presence_confidence=self.min_confidence,
                        min_tracking_confidence=0.4,
                    )
                    self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                    self.active_backend_name = "MediaPipe FaceLandmarker (Tasks API)"
                    return
            except Exception as exc:
                self.active_backend_name = f"MediaPipe Tasks Error: {str(exc)}"

        # 2. YOLOv8 Person / Face Detection
        if YOLO_AVAILABLE:
            try:
                self._yolo_model = YOLO("yolov8n.pt")
                self.active_backend_name = "YOLOv8 (Ultralytics)"
                return
            except Exception:
                pass

        # 3. OpenCV Haar Fallback
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar_cascade = cv2.CascadeClassifier(cascade_path)
            self.active_backend_name = "OpenCV (Haar Cascade Fallback)"
        except Exception:
            self._haar_cascade = None
            self.active_backend_name = "No Detection Backend Available"

    def detect(self, frame_rgb: np.ndarray) -> List[DetectedFace]:
        """
        Detect faces and extract 468 landmarks from an RGB frame.

        Args:
            frame_rgb: RGB image numpy array (H, W, 3).

        Returns:
            List[DetectedFace]: List of detected faces with bounding boxes and 468 landmarks.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return []

        h, w = frame_rgb.shape[:2]
        detected_faces: List[DetectedFace] = []

        # 1. MediaPipe Tasks API (Exact match with user's validated code)
        if self._landmarker is not None:
            try:
                # Ensure contiguous uint8 RGB array
                rgb_contiguous = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)
                results = self._landmarker.detect(mp_image)

                if results and results.face_landmarks:
                    for face_landmarks in results.face_landmarks:
                        coords = []
                        for lm in face_landmarks:
                            coords.append([lm.x * w, lm.y * h, lm.z * w])
                        landmarks_np = np.array(coords, dtype=np.float32)

                        # Bounding box enclosing the 468 landmarks
                        xs = landmarks_np[:, 0]
                        ys = landmarks_np[:, 1]
                        x_min, x_max = int(np.clip(xs.min(), 0, w)), int(np.clip(xs.max(), 0, w))
                        y_min, y_max = int(np.clip(ys.min(), 0, h)), int(np.clip(ys.max(), 0, h))

                        # Generous padding around the face
                        pad_x = int((x_max - x_min) * 0.12)
                        pad_y = int((y_max - y_min) * 0.18)
                        x = max(0, x_min - pad_x)
                        y = max(0, y_min - pad_y)
                        box_w = min(w - x, (x_max - x_min) + 2 * pad_x)
                        box_h = min(h - y, (y_max - y_min) + 2 * pad_y)

                        detected_faces.append(
                            DetectedFace(
                                bbox=(x, y, box_w, box_h),
                                confidence=0.95,
                                landmarks=landmarks_np,
                            )
                        )
                    if detected_faces:
                        return detected_faces
            except Exception:
                pass

        # 2. YOLOv8 Detection
        if self._yolo_model is not None:
            try:
                results = self._yolo_model.predict(frame_rgb, classes=[0], conf=self.min_confidence, verbose=False)
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        detected_faces.append(
                            DetectedFace(
                                bbox=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                                confidence=conf,
                                landmarks=None,
                            )
                        )
                if detected_faces:
                    return detected_faces
            except Exception:
                pass

        # 3. OpenCV Haar Cascade Fallback
        if self._haar_cascade is not None and not self._haar_cascade.empty():
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            gray_eq = cv2.equalizeHist(gray)
            faces = self._haar_cascade.detectMultiScale(
                gray_eq, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60)
            )
            for (x, y, box_w, box_h) in faces:
                detected_faces.append(
                    DetectedFace(
                        bbox=(int(x), int(y), int(box_w), int(box_h)),
                        confidence=0.8,
                        landmarks=None,
                    )
                )

        return detected_faces
