"""
head_pose.py - 3D Head Pose & Eye Gaze Estimation module.

Responsible for:
- Estimating 3D head orientation (Yaw, Pitch, Roll) using Perspective-n-Point (solvePnP)
- Estimating Eye Gaze direction (Iris tracking for looking far left/right/up/down)
- Combining Head Pose + Eye Gaze for full attention awareness
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class HeadPose:
    """Represents 3D head orientation angles in degrees."""
    yaw: float      # Horizontal turn (degrees): 0 = center, negative = left, positive = right
    pitch: float    # Vertical nod (degrees): 0 = center, negative = down, positive = up
    roll: float     # Tilt (degrees): 0 = center
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None


@dataclass
class EyeGazeInfo:
    """Represents eye gaze and iris tracking metrics."""
    h_ratio: float = 0.5                # 0.0 (far left) to 1.0 (far right), 0.5 is center
    v_ratio: float = 0.5                # 0.0 (far up) to 1.0 (far down), 0.5 is center
    direction: str = "Center"           # "Center", "Far Left", "Far Right", "Looking Up", "Looking Down"
    is_eye_looking_away: bool = False   # True if eyes are looking far away from screen
    left_iris_pt: Optional[Tuple[int, int]] = None
    right_iris_pt: Optional[Tuple[int, int]] = None


class HeadPoseEstimator:
    """Estimates 3D head orientation and eye gaze from facial landmarks."""

    MODEL_POINTS_3D = np.array(
        [
            (0.0, 0.0, 0.0),          # 1: Nose tip
            (0.0, 110.0, -25.0),      # 152: Chin
            (-65.0, -50.0, -30.0),    # 33: Left eye outer corner
            (65.0, -50.0, -30.0),     # 263: Right eye outer corner
            (-45.0, 55.0, -25.0),     # 61: Left mouth corner
            (45.0, 55.0, -25.0),      # 291: Right mouth corner
        ],
        dtype=np.float64,
    )

    LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

    # Eye & Iris Landmark Indices
    # Left eye: outer 33, inner 133, top 159, bottom 145, iris center 468
    # Right eye: inner 362, outer 263, top 386, bottom 374, iris center 473
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145
    LEFT_IRIS = 468

    RIGHT_EYE_INNER = 362
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374
    RIGHT_IRIS = 473

    def __init__(self):
        self.calibrated_yaw: float = 0.0
        self.calibrated_pitch: float = 0.0
        self.calibrated_roll: float = 0.0

    def calibrate(self, current_pose: HeadPose):
        """Set current head pose as neutral reference."""
        if current_pose is not None:
            self.calibrated_yaw = current_pose.yaw + self.calibrated_yaw
            self.calibrated_pitch = current_pose.pitch + self.calibrated_pitch
            self.calibrated_roll = current_pose.roll + self.calibrated_roll

    def reset_calibration(self):
        """Reset calibration offsets."""
        self.calibrated_yaw = 0.0
        self.calibrated_pitch = 0.0
        self.calibrated_roll = 0.0

    def estimate(
        self,
        landmarks: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> Optional[HeadPose]:
        """Estimate 3D head pose from landmarks."""
        if landmarks is None or len(landmarks) < 292:
            return None

        h, w = frame_shape[:2]

        image_points = []
        for idx in self.LANDMARK_INDICES:
            lm = landmarks[idx]
            image_points.append([float(lm[0]), float(lm[1])])

        image_points = np.array(image_points, dtype=np.float64)

        focal_length = float(w)
        center = (float(w / 2.0), float(h / 2.0))
        camera_matrix = np.array(
            [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rvec, tvec = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        raw_pitch = float(angles[0])
        raw_yaw = float(angles[1])
        raw_roll = float(angles[2])

        norm_yaw = raw_yaw - self.calibrated_yaw
        norm_pitch = raw_pitch - self.calibrated_pitch
        norm_roll = raw_roll - self.calibrated_roll

        return HeadPose(
            yaw=norm_yaw,
            pitch=norm_pitch,
            roll=norm_roll,
            rvec=rvec,
            tvec=tvec,
        )

    def estimate_eye_gaze(self, landmarks: np.ndarray) -> EyeGazeInfo:
        """
        Estimate eye gaze direction from iris position relative to eye corners.

        Args:
            landmarks: Array of landmark coordinates.

        Returns:
            EyeGazeInfo with horizontal/vertical ratios and looking away detection.
        """
        if landmarks is None or len(landmarks) < 468:
            return EyeGazeInfo()

        num_pts = len(landmarks)
        h_ratios = []
        v_ratios = []
        left_iris_pt = None
        right_iris_pt = None

        # Left Eye (from image perspective, subject's right eye)
        if num_pts > self.LEFT_IRIS:
            left_iris = landmarks[self.LEFT_IRIS]
            left_outer = landmarks[self.LEFT_EYE_OUTER]
            left_inner = landmarks[self.LEFT_EYE_INNER]
            left_top = landmarks[self.LEFT_EYE_TOP]
            left_bottom = landmarks[self.LEFT_EYE_BOTTOM]

            left_iris_pt = (int(left_iris[0]), int(left_iris[1]))

            eye_w = np.hypot(left_inner[0] - left_outer[0], left_inner[1] - left_outer[1])
            eye_h = np.hypot(left_bottom[0] - left_top[0], left_bottom[1] - left_top[1])

            if eye_w > 4:
                # Relative horizontal distance (0: outer corner / image left, 1: inner corner / image right)
                h_r = float((left_iris[0] - min(left_outer[0], left_inner[0])) / (abs(left_inner[0] - left_outer[0]) + 1e-5))
                h_ratios.append(np.clip(h_r, 0.0, 1.0))

            if eye_h > 2:
                v_r = float((left_iris[1] - min(left_top[1], left_bottom[1])) / (abs(left_bottom[1] - left_top[1]) + 1e-5))
                v_ratios.append(np.clip(v_r, 0.0, 1.0))

        # Right Eye
        if num_pts > self.RIGHT_IRIS:
            right_iris = landmarks[self.RIGHT_IRIS]
            right_inner = landmarks[self.RIGHT_EYE_INNER]
            right_outer = landmarks[self.RIGHT_EYE_OUTER]
            right_top = landmarks[self.RIGHT_EYE_TOP]
            right_bottom = landmarks[self.RIGHT_EYE_BOTTOM]

            right_iris_pt = (int(right_iris[0]), int(right_iris[1]))

            eye_w = np.hypot(right_outer[0] - right_inner[0], right_outer[1] - right_inner[1])
            eye_h = np.hypot(right_bottom[0] - right_top[0], right_bottom[1] - right_top[1])

            if eye_w > 4:
                h_r = float((right_iris[0] - min(right_inner[0], right_outer[0])) / (abs(right_outer[0] - right_inner[0]) + 1e-5))
                h_ratios.append(np.clip(h_r, 0.0, 1.0))

            if eye_h > 2:
                v_r = float((right_iris[1] - min(right_top[1], right_bottom[1])) / (abs(right_bottom[1] - right_top[1]) + 1e-5))
                v_ratios.append(np.clip(v_r, 0.0, 1.0))

        avg_h = float(np.mean(h_ratios)) if h_ratios else 0.5
        avg_v = float(np.mean(v_ratios)) if v_ratios else 0.5

        # Classify Eye Gaze
        direction = "Center"
        is_away = False

        if avg_h < 0.32:
            direction = "Far Left"
            is_away = True
        elif avg_h > 0.68:
            direction = "Far Right"
            is_away = True
        elif avg_v < 0.28:
            direction = "Looking Up"
            is_away = True
        elif avg_v > 0.72:
            direction = "Looking Down"
            is_away = True

        return EyeGazeInfo(
            h_ratio=avg_h,
            v_ratio=avg_v,
            direction=direction,
            is_eye_looking_away=is_away,
            left_iris_pt=left_iris_pt,
            right_iris_pt=right_iris_pt,
        )

    @classmethod
    def get_nose_projection_endpoints(
        cls,
        head_pose: HeadPose,
        landmarks: np.ndarray,
        frame_shape: Tuple[int, int],
        axis_length: float = 90.0,
    ) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Compute start and end points of the 3D gaze/orientation vector."""
        if head_pose.rvec is None or head_pose.tvec is None or landmarks is None:
            return None

        h, w = frame_shape[:2]
        focal_length = float(w)
        center = (float(w / 2.0), float(h / 2.0))
        camera_matrix = np.array(
            [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        axis_3d = np.array([(0.0, 0.0, axis_length)], dtype=np.float64)

        projected_end, _ = cv2.projectPoints(
            axis_3d, head_pose.rvec, head_pose.tvec, camera_matrix, dist_coeffs
        )

        p_start = (int(landmarks[1][0]), int(landmarks[1][1]))
        p_end = (int(projected_end[0][0][0]), int(projected_end[0][0][1]))

        return p_start, p_end
