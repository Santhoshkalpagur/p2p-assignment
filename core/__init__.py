"""Core logic package for Face Behaviour Monitor."""

from .camera import Camera
from .face_detection import DetectedFace, FaceDetector
from .face_tracking import FaceTracker, TrackedFace
from .head_pose import HeadPose, HeadPoseEstimator, EyeGazeInfo
from .behaviour import BehaviourEngine, BehaviourState, PersonBehaviourInfo
from .monitoring import MonitoringEngine, MonitoringState
from .events import BehaviourEvent, EventManager, EventType

__all__ = [
    "Camera",
    "FaceDetector",
    "DetectedFace",
    "FaceTracker",
    "TrackedFace",
    "HeadPose",
    "HeadPoseEstimator",
    "EyeGazeInfo",
    "BehaviourEngine",
    "BehaviourState",
    "PersonBehaviourInfo",
    "MonitoringEngine",
    "MonitoringState",
    "BehaviourEvent",
    "EventManager",
    "EventType",
]
