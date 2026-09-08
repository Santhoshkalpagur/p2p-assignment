"""
face_tracking.py - Multi-face tracking module.

Responsible for:
- Tracking detected faces across consecutive video frames
- Assigning persistent sequential IDs (Person-1, Person-2, etc.)
- Handling temporary occlusions and face disappearances
- Maintaining tracking state completely independent of UI
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .face_detection import DetectedFace


@dataclass
class TrackedFace:
    """Represents a tracked individual across time."""
    person_id: str                          # e.g., "Person-1"
    bbox: Tuple[int, int, int, int]         # (x, y, w, h)
    centroid: Tuple[int, int]               # (cx, cy)
    confidence: float
    landmarks: Optional[np.ndarray] = None  # (N, 2) or (N, 3) landmarks
    disappeared_count: int = 0              # Consecutive frames lost


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union (IoU) between two bounding boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    yb = min(box_a[1] + box_a[3], box_b[1] + box_b[3])

    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter_area = inter_w * inter_h

    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union_area = float(area_a + area_b - inter_area)

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


class FaceTracker:
    """Tracks multiple faces across frames using Centroid & IoU association."""

    def __init__(self, max_disappeared: int = 30, max_distance: float = 120.0):
        """
        Initialize the face tracker.

        Args:
            max_disappeared: Maximum consecutive frames a face can be missing before removal.
            max_distance: Maximum centroid distance threshold in pixels for matching.
        """
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

        self._next_person_id_num = 1
        self._tracked_faces: Dict[str, TrackedFace] = {}

    def reset(self):
        """Reset tracker state and ID counter."""
        self._next_person_id_num = 1
        self._tracked_faces.clear()

    @property
    def active_person_ids(self) -> List[str]:
        """Return list of active tracked person IDs."""
        return list(self._tracked_faces.keys())

    def _register(self, face: DetectedFace) -> str:
        """Register a newly detected face with a new Person-N ID."""
        person_id = f"Person-{self._next_person_id_num}"
        self._next_person_id_num += 1

        x, y, w, h = face.bbox
        cx, cy = int(x + w / 2), int(y + h / 2)

        self._tracked_faces[person_id] = TrackedFace(
            person_id=person_id,
            bbox=face.bbox,
            centroid=(cx, cy),
            confidence=face.confidence,
            landmarks=face.landmarks,
            disappeared_count=0,
        )
        return person_id

    def _deregister(self, person_id: str):
        """Deregister a face that has been lost for too long."""
        if person_id in self._tracked_faces:
            del self._tracked_faces[person_id]

    def update(self, detected_faces: List[DetectedFace]) -> List[TrackedFace]:
        """
        Update tracking state with new detections from the current frame.

        Args:
            detected_faces: List of DetectedFace objects from the face detector.

        Returns:
            List[TrackedFace]: List of currently active tracked faces.
        """
        # If no faces detected, mark all existing tracks as disappeared
        if len(detected_faces) == 0:
            to_remove = []
            for person_id, tracked in self._tracked_faces.items():
                tracked.disappeared_count += 1
                if tracked.disappeared_count > self.max_disappeared:
                    to_remove.append(person_id)
            for pid in to_remove:
                self._deregister(pid)
            return list(self._tracked_faces.values())

        # Compute centroids for new detections
        new_centroids = []
        for face in detected_faces:
            x, y, w, h = face.bbox
            new_centroids.append((int(x + w / 2), int(y + h / 2)))

        # If currently tracking nothing, register all new detections
        if len(self._tracked_faces) == 0:
            for face in detected_faces:
                self._register(face)
            return list(self._tracked_faces.values())

        # Match existing tracked faces with new detections
        person_ids = list(self._tracked_faces.keys())
        existing_centroids = [self._tracked_faces[pid].centroid for pid in person_ids]

        # Compute cost matrix (Euclidean distances)
        cost_matrix = np.zeros((len(existing_centroids), len(new_centroids)), dtype=np.float32)
        for i, ec in enumerate(existing_centroids):
            for j, nc in enumerate(new_centroids):
                dist = np.hypot(ec[0] - nc[0], ec[1] - nc[1])
                # Combine distance with negative IoU bonus
                iou = compute_iou(self._tracked_faces[person_ids[i]].bbox, detected_faces[j].bbox)
                cost_matrix[i, j] = dist - (iou * 50.0)

        # Greedy matching by minimum cost
        used_rows = set()
        used_cols = set()

        # Sort all (row, col) pairs by cost
        flat_indices = np.argsort(cost_matrix, axis=None)
        for flat_idx in flat_indices:
            row = int(flat_idx // cost_matrix.shape[1])
            col = int(flat_idx % cost_matrix.shape[1])

            if row in used_rows or col in used_cols:
                continue

            # Check maximum spatial distance threshold
            raw_dist = np.hypot(
                existing_centroids[row][0] - new_centroids[col][0],
                existing_centroids[row][1] - new_centroids[col][1],
            )
            if raw_dist > self.max_distance:
                continue

            # Update tracked face
            pid = person_ids[row]
            matched_face = detected_faces[col]
            self._tracked_faces[pid].bbox = matched_face.bbox
            self._tracked_faces[pid].centroid = new_centroids[col]
            self._tracked_faces[pid].confidence = matched_face.confidence
            self._tracked_faces[pid].landmarks = matched_face.landmarks
            self._tracked_faces[pid].disappeared_count = 0

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing tracks
        for row in range(len(existing_centroids)):
            if row not in used_rows:
                pid = person_ids[row]
                self._tracked_faces[pid].disappeared_count += 1
                if self._tracked_faces[pid].disappeared_count > self.max_disappeared:
                    self._deregister(pid)

        # Handle unmatched new detections (register as new people)
        for col in range(len(new_centroids)):
            if col not in used_cols:
                self._register(detected_faces[col])

        return list(self._tracked_faces.values())
