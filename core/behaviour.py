"""
behaviour.py - Behaviour classification and temporal smoothing engine.

Responsible for:
- Fusing 3D Head Orientation (Yaw/Pitch) with Eye Gaze (Iris tracking)
- Classifying attention into:
  * "Looking Toward" (Attentive to screen/camera)
  * "Looking Away" (Head turned OR Eyes shifted far left/right/away)
- Applying exponential smoothing and debounce logic
"""

from dataclasses import dataclass
from typing import Dict, Optional
from .head_pose import HeadPose, EyeGazeInfo


class BehaviourState:
    LOOKING_TOWARD = "Looking Toward"
    LOOKING_AWAY = "Looking Away"
    UNKNOWN = "Unknown"


@dataclass
class PersonBehaviourInfo:
    """Stores smoothed behavioural and gaze metrics for an individual."""
    state: str = BehaviourState.LOOKING_TOWARD
    raw_state: str = BehaviourState.LOOKING_TOWARD
    reason: str = "Attentive"
    gaze_direction: str = "Center"
    smoothed_yaw: float = 0.0
    smoothed_pitch: float = 0.0
    smoothed_roll: float = 0.0
    consecutive_state_frames: int = 0


class BehaviourEngine:
    """Classifies head pose and eye gaze into attention behaviour with temporal smoothing."""

    def __init__(
        self,
        yaw_threshold: float = 20.0,      # Degrees: |yaw| > threshold => Head Looking Away
        pitch_threshold: float = 40.0,    # Degrees: |pitch| > threshold => Head Looking Away
        enable_eye_gaze: bool = True,     # Fuse iris eye tracking
        ema_alpha: float = 0.45,          # Smoothing factor
        debounce_frames: int = 3,         # Frames required to confirm state change
    ):
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.enable_eye_gaze = enable_eye_gaze
        self.ema_alpha = ema_alpha
        self.debounce_frames = debounce_frames

        self._person_histories: Dict[str, PersonBehaviourInfo] = {}

    def reset(self):
        """Reset all tracked history."""
        self._person_histories.clear()

    def update(
        self,
        person_id: str,
        head_pose: Optional[HeadPose],
        eye_gaze: Optional[EyeGazeInfo] = None,
    ) -> PersonBehaviourInfo:
        """
        Update behaviour analysis for a specific person.

        Args:
            person_id: Unique person ID.
            head_pose: 3D head orientation or None.
            eye_gaze: Eye gaze metrics or None.

        Returns:
            PersonBehaviourInfo with smoothed angles, gaze direction, and state reason.
        """
        if person_id not in self._person_histories:
            self._person_histories[person_id] = PersonBehaviourInfo()

        info = self._person_histories[person_id]

        if head_pose is None:
            raw_state = BehaviourState.LOOKING_AWAY
            reason = "Face Lost / Occluded"
        else:
            # 1. Exponential Moving Average Smoothing for Head Pose
            alpha = self.ema_alpha
            info.smoothed_yaw = (alpha * head_pose.yaw) + ((1.0 - alpha) * info.smoothed_yaw)
            info.smoothed_pitch = (alpha * head_pose.pitch) + ((1.0 - alpha) * info.smoothed_pitch)
            info.smoothed_roll = (alpha * head_pose.roll) + ((1.0 - alpha) * info.smoothed_roll)

            head_away = (
                abs(info.smoothed_yaw) > self.yaw_threshold
                or abs(info.smoothed_pitch) > self.pitch_threshold
            )

            # 2. Eye Gaze evaluation
            eye_away = False
            gaze_dir = "Center"
            if self.enable_eye_gaze and eye_gaze is not None:
                gaze_dir = eye_gaze.direction
                eye_away = eye_gaze.is_eye_looking_away

            info.gaze_direction = gaze_dir

            # 3. Decision Fusion
            if head_away:
                raw_state = BehaviourState.LOOKING_AWAY
                reason = f"Head Turned ({abs(info.smoothed_yaw):.0f}°/{abs(info.smoothed_pitch):.0f}°)"
            elif eye_away:
                raw_state = BehaviourState.LOOKING_AWAY
                reason = f"Eyes Looking {gaze_dir}"
            else:
                raw_state = BehaviourState.LOOKING_TOWARD
                reason = "Attentive (Head & Eyes Forward)"

        info.raw_state = raw_state
        info.reason = reason

        # 4. Debounce / Hysteresis
        if raw_state == info.state:
            info.consecutive_state_frames = 0
        else:
            info.consecutive_state_frames += 1
            if info.consecutive_state_frames >= self.debounce_frames:
                info.state = raw_state
                info.consecutive_state_frames = 0

        return info

    def get_info(self, person_id: str) -> Optional[PersonBehaviourInfo]:
        """Retrieve latest behaviour info for a person."""
        return self._person_histories.get(person_id)
