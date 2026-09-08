"""
components.py - Visual presentation components and video overlay rendering.
"""

from typing import Dict, List, Optional
import cv2
import numpy as np

from core.face_tracking import TrackedFace
from core.head_pose import HeadPose, HeadPoseEstimator, EyeGazeInfo
from core.behaviour import BehaviourState, PersonBehaviourInfo

# Color Palette (RGB format for Streamlit image rendering)
_COLOR_RED = (255, 40, 40)             # Bright Red - "Away" bounding box & alert
_COLOR_RED_BADGE = (180, 20, 20)       # Dark Red - "Away" badge fill
_COLOR_GREEN = (46, 204, 113)          # Green - "Toward" / attentive box
_COLOR_GREEN_BADGE = (26, 120, 65)     # Dark Green - "Toward" badge fill
_COLOR_CYAN = (0, 215, 255)            # Cyan - monitored target highlight
_COLOR_CYAN_BADGE = (0, 120, 150)      # Dark Cyan - monitored badge fill
_COLOR_BLUE = (80, 160, 240)           # Soft Blue - secondary tracked person
_COLOR_BLUE_BADGE = (35, 75, 120)      # Dark Blue - secondary badge fill
_COLOR_YELLOW = (255, 220, 50)         # Yellow - iris / pupil dots
_COLOR_WHITE = (255, 255, 255)         # White - text / corner highlights


def draw_tracked_faces_overlay(
    frame_rgb: np.ndarray,
    tracked_faces: List[TrackedFace],
    monitored_person_id: Optional[str] = None,
    behaviour_map: Optional[Dict[str, PersonBehaviourInfo]] = None,
    poses_map: Optional[Dict[str, HeadPose]] = None,
    gaze_map: Optional[Dict[str, EyeGazeInfo]] = None,
    draw_landmarks: bool = False,
    draw_head_pose_axis: bool = True,
    draw_pupil_tracker: bool = True,
) -> np.ndarray:
    """
    Draw bounding boxes, ID badges, behaviour tags, 3D pose vectors, iris pupils, and landmarks.
    """
    if frame_rgb is None or len(tracked_faces) == 0:
        return frame_rgb

    annotated = frame_rgb.copy()
    h_img, w_img = annotated.shape[:2]

    for face in tracked_faces:
        x, y, w, h = face.bbox
        is_monitored = (face.person_id == monitored_person_id)

        # Behaviour info
        beh_info = behaviour_map.get(face.person_id) if behaviour_map else None
        current_beh = beh_info.state if beh_info else BehaviourState.LOOKING_TOWARD
        is_looking_away = (current_beh == BehaviourState.LOOKING_AWAY)

        # 1. Landmarks (Optional)
        if draw_landmarks and face.landmarks is not None:
            for pt in face.landmarks:
                px, py = int(pt[0]), int(pt[1])
                if 0 <= px < w_img and 0 <= py < h_img:
                    cv2.circle(annotated, (px, py), 1, _COLOR_GREEN, -1)

        # 2. Eye Gaze / Pupil Iris Points
        if draw_pupil_tracker and gaze_map and face.person_id in gaze_map:
            gaze = gaze_map[face.person_id]
            if gaze.left_iris_pt:
                cv2.circle(annotated, gaze.left_iris_pt, 3, _COLOR_YELLOW, -1)
                cv2.circle(annotated, gaze.left_iris_pt, 5, _COLOR_WHITE, 1)
            if gaze.right_iris_pt:
                cv2.circle(annotated, gaze.right_iris_pt, 3, _COLOR_YELLOW, -1)
                cv2.circle(annotated, gaze.right_iris_pt, 5, _COLOR_WHITE, 1)

        # 3. 3D Head Pose Orientation Pointer (Nose Vector)
        if draw_head_pose_axis and poses_map and face.person_id in poses_map:
            pose = poses_map[face.person_id]
            if pose is not None and face.landmarks is not None:
                pts = HeadPoseEstimator.get_nose_projection_endpoints(
                    pose, face.landmarks, (h_img, w_img), axis_length=95.0
                )
                if pts is not None:
                    p_start, p_end = pts
                    line_color = _COLOR_RED if is_looking_away else _COLOR_GREEN
                    cv2.arrowedLine(annotated, p_start, p_end, line_color, 3, tipLength=0.25, line_type=cv2.LINE_AA)
                    cv2.circle(annotated, p_start, 4, _COLOR_WHITE, -1)

        # 4. Color Scheme Selection (Prominent RED for Looking Away)
        if is_looking_away:
            box_color = _COLOR_RED             # Bright RED bounding box for Away
            badge_bg = _COLOR_RED_BADGE
            border_thick = 3
        elif is_monitored:
            box_color = _COLOR_CYAN            # Cyan for monitored target
            badge_bg = _COLOR_CYAN_BADGE
            border_thick = 3
        else:
            box_color = _COLOR_BLUE            # Blue for other people
            badge_bg = _COLOR_BLUE_BADGE
            border_thick = 2

        # Draw main bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, border_thick, lineType=cv2.LINE_AA)

        # Corner accents for monitored target
        if is_monitored:
            corner_len = min(20, int(w * 0.2), int(h * 0.2))
            accent_color = _COLOR_RED if is_looking_away else _COLOR_WHITE
            # Corners
            cv2.line(annotated, (x, y), (x + corner_len, y), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x, y), (x, y + corner_len), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y), (x + w - corner_len, y), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y), (x + w, y + corner_len), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x, y + h), (x + corner_len, y + h), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x, y + h), (x, y + h - corner_len), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y + h), (x + w - corner_len, y + h), accent_color, 3, cv2.LINE_AA)
            cv2.line(annotated, (x + w, y + h), (x + w, y + h - corner_len), accent_color, 3, cv2.LINE_AA)

        # 5. Header Badge: ID + Behaviour Tag
        beh_short = "AWAY" if is_looking_away else "TOWARD"
        gaze_hint = f" ({beh_info.gaze_direction})" if (beh_info and beh_info.gaze_direction != "Center") else ""
        label_text = f"{'★ ' if is_monitored else ''}{face.person_id} [{beh_short}{gaze_hint}]"

        font_scale = 0.50
        font_thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        badge_y1 = max(0, y - text_h - 10)
        badge_y2 = y
        cv2.rectangle(annotated, (x, badge_y1), (x + text_w + 14, badge_y2), badge_bg, -1)
        cv2.rectangle(annotated, (x, badge_y1), (x + text_w + 14, badge_y2), box_color, 1)

        cv2.putText(
            annotated,
            label_text,
            (x + 6, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            _COLOR_WHITE,
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated