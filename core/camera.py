"""
camera.py - Camera acquisition layer.

Responsible for:
- Opening webcam devices
- Reading frames cleanly and converting colour spaces
- Setting frame resolutions
- Releasing camera resources safely
- Handling camera disconnections and errors gracefully
- Providing simulated test frames when hardware is unavailable
"""

import time
from typing import Optional, Tuple
import cv2
import numpy as np


class Camera:
    """Encapsulates webcam video capture with OpenCV."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps_target: int = 30,
        simulate_if_missing: bool = False,
    ):
        """
        Initialize camera settings.

        Args:
            camera_index: Index of the video device (default 0).
            width: Target frame width in pixels.
            height: Target frame height in pixels.
            fps_target: Target frame rate.
            simulate_if_missing: If True, falls back to a simulated test stream
                                 if no physical camera is accessible.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps_target = fps_target
        self.simulate_if_missing = simulate_if_missing

        self._capture: Optional[cv2.VideoCapture] = None
        self._is_simulated: bool = False
        self._last_error: Optional[str] = None
        self._frame_count: int = 0
        self._start_time: float = 0.0

    @property
    def is_opened(self) -> bool:
        """Check if camera device is active and open."""
        if self._is_simulated:
            return True
        return self._capture is not None and self._capture.isOpened()

    @property
    def is_simulated(self) -> bool:
        """True if the camera is running in simulation mode."""
        return self._is_simulated

    @property
    def last_error(self) -> Optional[str]:
        """Return the most recent error message, if any."""
        return self._last_error

    def start(self) -> bool:
        """
        Open the camera device.

        Returns:
            bool: True if camera successfully opened (or simulated), False otherwise.
        """
        self._last_error = None
        self._is_simulated = False
        self._frame_count = 0
        self._start_time = time.time()

        # Try default backend first; on Windows, cv2.CAP_DSHOW can also be used if needed
        try:
            self._capture = cv2.VideoCapture(self.camera_index)
            if not self._capture.isOpened():
                # Try CAP_DSHOW on Windows
                self._capture.release()
                self._capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

            if self._capture.isOpened():
                self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self._capture.set(cv2.CAP_PROP_FPS, self.fps_target)
                return True
            else:
                self._last_error = f"Failed to open camera device at index {self.camera_index}."
        except Exception as exc:
            self._last_error = f"Camera initialization error: {str(exc)}"

        if self.simulate_if_missing:
            self._is_simulated = True
            self._last_error = None
            return True

        return False

    def read_frame(self, to_rgb: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the next frame from the camera.

        Args:
            to_rgb: If True, converts BGR (OpenCV default) to RGB (Streamlit / standard).

        Returns:
            Tuple[bool, Optional[np.ndarray]]: (Success flag, Image array or None)
        """
        if self._is_simulated:
            return True, self._generate_simulated_frame(to_rgb=to_rgb)

        if self._capture is None or not self._capture.isOpened():
            self._last_error = "Camera is not currently open."
            return False, None

        ret, frame = self._capture.read()
        if not ret or frame is None:
            self._last_error = "Failed to grab frame from camera device."
            return False, None

        self._frame_count += 1

        if to_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return True, frame

    def _generate_simulated_frame(self, to_rgb: bool = True) -> np.ndarray:
        """Generates a synthetic animated test pattern frame for headless/test environments."""
        self._frame_count += 1
        elapsed = time.time() - self._start_time

        # Create dark gradient background
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 0] = np.linspace(20, 45, self.width, dtype=np.uint8)
        frame[:, :, 1] = np.linspace(25, 30, self.height, dtype=np.uint8)[:, None]
        frame[:, :, 2] = 50

        # Draw moving test circle
        cx = int((self.width / 2) + np.sin(elapsed * 2) * (self.width / 4))
        cy = int((self.height / 2) + np.cos(elapsed * 2) * (self.height / 6))
        cv2.circle(frame, (cx, cy), 40, (0, 200, 255), -1)
        cv2.circle(frame, (cx, cy), 45, (255, 255, 255), 2)

        # Overlay diagnostics text
        cv2.putText(
            frame,
            "SIMULATED CAMERA STREAM (NO DEVICE DETECTED)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Frame: {self._frame_count} | Elapsed: {elapsed:.1f}s",
            (20, self.height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )

        if to_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        return frame

    def release(self) -> None:
        """Release the camera hardware and clean up."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None
        self._is_simulated = False

    def stop(self) -> None:
        """Alias for release()."""
        self.release()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
