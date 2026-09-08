"""
head_pose.py - 3D Head Pose Estimation module.

Responsible for:
- Estimating accurate head orientation (Yaw, Pitch, Roll in degrees) using Perspective-n-Point (solvePnP)
- Computing 3D directional gaze/nose projection vectors
- Calibrating neutral orientation
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class HeadPose:
    """Represents 3D head orientation angles in degrees."""
    yaw: float      # Horizontal turn (degrees): 0 = center, negative = left, positive = right
    pitch: float    # Vertical nod (degrees): 0 = center, negative = looking down, positive = looking up
    roll: float     # Tilt (degrees): 0 = center, head tilted to shoulder
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None


class HeadPoseEstimator:
    """Estimates 3D head orientation using SolvePnP on facial landmarks."""

    # Canonical 3D facial model points (in mm, aligned with image coordinate frame where +Y is down, +Z is forward)
    # Landmark indices:
    # 1: Nose tip
    # 152: Chin
    # 33: Left eye outer corner (image left)
    # 263: Right eye outer corner (image right)
    # 61: Left mouth corner (image left)
    # 291: Right mouth corner (image right)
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

    def __init__(self):
        self.calibrated_yaw: float = 0.0
        self.calibrated_pitch: float = 0.0
        self.calibrated_roll: float = 0.0

    def calibrate(self, current_pose: HeadPose):
        """Set current head pose as neutral 0,0,0 reference."""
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
        """
        Estimate 3D head pose from 2D/3D facial landmarks.

        Args:
            landmarks: Array of landmark points (shape (N, 2) or (N, 3)).
            frame_shape: (height, width) of the video frame.

        Returns:
            Optional[HeadPose]: HeadPose with normalized degrees.
        """
        if landmarks is None or len(landmarks) < 292:
            return None

        h, w = frame_shape[:2]

        # Extract 2D image coordinates
        image_points = []
        for idx in self.LANDMARK_INDICES:
            lm = landmarks[idx]
            image_points.append([float(lm[0]), float(lm[1])])

        image_points = np.array(image_points, dtype=np.float64)

        # Camera Intrinsic Matrix approximation
        focal_length = float(w)
        center = (float(w / 2.0), float(h / 2.0))
        camera_matrix = np.array(
            [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Solve Perspective-n-Point
        success, rvec, tvec = cv2.solvePnP(
            self.MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return None

        # Rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)

        # Decompose rotation matrix into Euler angles using RQDecomp3x3 (returns angles in degrees directly!)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        raw_pitch = float(angles[0])
        raw_yaw = float(angles[1])
        raw_roll = float(angles[2])

        # Normalize angles relative to camera front view
        # When looking straight: yaw ~ 0, pitch ~ 0, roll ~ 0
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

    @classmethod
    def get_nose_projection_endpoints(
        cls,
        head_pose: HeadPose,
        landmarks: np.ndarray,
        frame_shape: Tuple[int, int],
        axis_length: float = 90.0,
    ) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """
        Compute start (nose tip) and end points of the 3D gaze/orientation vector.

        Returns:
            Tuple[(x_start, y_start), (x_end, y_end)] or None.
        """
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

        # 3D vector extending straight forward along Z-axis
        axis_3d = np.array([(0.0, 0.0, axis_length)], dtype=np.float64)

        projected_end, _ = cv2.projectPoints(
            axis_3d, head_pose.rvec, head_pose.tvec, camera_matrix, dist_coeffs
        )

        p_start = (int(landmarks[1][0]), int(landmarks[1][1]))
        p_end = (int(projected_end[0][0][0]), int(projected_end[0][0][1]))

        return p_start, p_end
