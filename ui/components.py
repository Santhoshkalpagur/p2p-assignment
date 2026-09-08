"""
components.py - Visual presentation components and video overlay rendering.
"""

from typing import List, Optional
import cv2
import numpy as np

from core.face_tracking import TrackedFace


def draw_tracked_faces_overlay(
    frame_rgb: np.ndarray,
    tracked_faces: List[TrackedFace],
    monitored_person_id: Optional[str] = None,
    draw_landmarks: bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes, ID badges, and landmark dots on the RGB video frame.

    Args:
        frame_rgb: Base RGB image frame.
        tracked_faces: List of currently tracked faces.
        monitored_person_id: The ID of the currently selected target (e.g., "Person-1").
        draw_landmarks: If True, draws the 468 landmark mesh points.

    Returns:
        np.ndarray: Annotated RGB frame copy.
    """
    if frame_rgb is None or len(tracked_faces) == 0:
        return frame_rgb

    annotated = frame_rgb.copy()
    h_img, w_img = annotated.shape[:2]

    for face in tracked_faces:
        x, y, w, h = face.bbox
        is_monitored = (face.person_id == monitored_person_id)

        # Draw 468 landmark points if available
        if draw_landmarks and face.landmarks is not None:
            for pt in face.landmarks:
                px, py = int(pt[0]), int(pt[1])
                if 0 <= px < w_img and 0 <= py < h_img:
                    cv2.circle(annotated, (px, py), 1, (50, 255, 120), -1)

        # Color schemes (RGB format)
        if is_monitored:
            box_color = (0, 220, 255)       # Cyan for monitored target
            bg_color = (0, 140, 180)
            text_color = (255, 255, 255)
            border_thickness = 3
        else:
            box_color = (100, 180, 246)     # Soft blue for other detected people
            bg_color = (40, 60, 90)
            text_color = (230, 230, 230)
            border_thickness = 2

        # Draw main bounding box
        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            box_color,
            border_thickness,
            lineType=cv2.LINE_AA,
        )

        # Draw corner accents for monitored target
        if is_monitored:
            corner_len = min(20, int(w * 0.2), int(h * 0.2))
            accent_color = (255, 255, 255)
            # Top-left
            cv2.line(annotated, (x, y), (x + corner_len, y), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x, y), (x, y + corner_len), accent_color, 3, cv2.LINE_AA)
            # Top-right
            cv2.line(annotated, (x + w, y), (x + w - corner_len, y), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y), (x + w, y + corner_len), accent_color, 3, cv2.LINE_AA)
            # Bottom-left
            cv2.line(annotated, (x, y + h), (x + corner_len, y + h), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x, y + h), (x, y + h - corner_len), accent_color, 3, cv2.LINE_AA)
            # Bottom-right
            cv2.line(annotated, (x + w, y + h), (x + w - corner_len, y + h), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y + h), (x + w, y + h - corner_len), accent_color, 3, cv2.LINE_AA)

        # Label badge
        label_text = f"★ {face.person_id}" if is_monitored else face.person_id
        font_scale = 0.55
        font_thickness = 2

        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )

        # Draw label background header
        badge_y1 = max(0, y - text_h - 10)
        badge_y2 = y
        cv2.rectangle(
            annotated,
            (x, badge_y1),
            (x + text_w + 12, badge_y2),
            bg_color,
            -1,
        )
        cv2.rectangle(
            annotated,
            (x, badge_y1),
            (x + text_w + 12, badge_y2),
            box_color,
            1,
        )

        # Draw label text
        cv2.putText(
            annotated,
            label_text,
            (x + 6, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated
