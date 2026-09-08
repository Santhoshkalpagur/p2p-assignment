"""
behaviour.py - Behaviour classification and temporal smoothing engine.

Responsible for:
- Converting 3D head pose angles (Yaw, Pitch, Roll) into behaviour states:
  * "Looking Toward" (Attentive)
  * "Looking Away" (Distracted)
- Applying exponential moving average (EMA) smoothing to reduce jitter
- Implementing debounce/hysteresis logic to prevent flickering state transitions
- Operating purely on data without any UI/presentation coupling
"""

from dataclasses import dataclass
from typing import Dict, Optional
from .head_pose import HeadPose


class BehaviourState:
    LOOKING_TOWARD = "Looking Toward"
    LOOKING_AWAY = "Looking Away"
    UNKNOWN = "Unknown"


@dataclass
class PersonBehaviourInfo:
    """Stores smoothed behavioural metrics for an individual."""
    state: str = BehaviourState.LOOKING_TOWARD
    raw_state: str = BehaviourState.LOOKING_TOWARD
    smoothed_yaw: float = 0.0
    smoothed_pitch: float = 0.0
    smoothed_roll: float = 0.0
    consecutive_state_frames: int = 0


class BehaviourEngine:
    """Classifies head orientation into behaviour states with temporal smoothing."""

    def __init__(
        self,
        yaw_threshold: float = 22.0,      # Degrees: |yaw| > threshold => Looking Away
        pitch_threshold: float = 18.0,    # Degrees: |pitch| > threshold => Looking Away
        ema_alpha: float = 0.45,          # Smoothing factor (0.0 to 1.0)
        debounce_frames: int = 4,         # Consecutive frames required to transition state
    ):
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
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
    ) -> PersonBehaviourInfo:
        """
        Update behaviour analysis for a specific person.

        Args:
            person_id: Unique identifier for the person (e.g., "Person-1").
            head_pose: HeadPose dataclass with yaw, pitch, roll, or None if pose lost.

        Returns:
            PersonBehaviourInfo: Smoothed angles and stabilized behaviour state.
        """
        if person_id not in self._person_histories:
            self._person_histories[person_id] = PersonBehaviourInfo()

        info = self._person_histories[person_id]

        if head_pose is None:
            # If head pose cannot be calculated (e.g. head completely turned away), classify as Looking Away
            raw_state = BehaviourState.LOOKING_AWAY
        else:
            # 1. Apply Exponential Moving Average (EMA) smoothing
            alpha = self.ema_alpha
            info.smoothed_yaw = (alpha * head_pose.yaw) + ((1.0 - alpha) * info.smoothed_yaw)
            info.smoothed_pitch = (alpha * head_pose.pitch) + ((1.0 - alpha) * info.smoothed_pitch)
            info.smoothed_roll = (alpha * head_pose.roll) + ((1.0 - alpha) * info.smoothed_roll)

            # 2. Threshold classification
            is_looking_away = (
                abs(info.smoothed_yaw) > self.yaw_threshold
                or abs(info.smoothed_pitch) > self.pitch_threshold
            )

            raw_state = BehaviourState.LOOKING_AWAY if is_looking_away else BehaviourState.LOOKING_TOWARD

        info.raw_state = raw_state

        # 3. Debounce / Hysteresis State Transition Logic
        if raw_state == info.state:
            info.consecutive_state_frames = 0
        else:
            info.consecutive_state_frames += 1
            if info.consecutive_state_frames >= self.debounce_frames:
                # Confirm state change
                info.state = raw_state
                info.consecutive_state_frames = 0

        return info

    def get_info(self, person_id: str) -> Optional[PersonBehaviourInfo]:
        """Retrieve the latest behaviour info for a person."""
        return self._person_histories.get(person_id)
