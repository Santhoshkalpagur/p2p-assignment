"""
layout.py - Presentation layout and UI structuring.
"""

from typing import Any, Dict, List
import pandas as pd
import streamlit as st

from core.camera import Camera
from core.events import BehaviourEvent


def render_header():
    """Render top application banner."""
    st.markdown(
        """
        <div class="dashboard-header">
            <h1 class="dashboard-title">👁️ Face Behaviour Monitor</h1>
            <p class="dashboard-subtitle">Real-Time Attention, 3D Head Pose, Eye Gaze & Alert Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(available_targets: List[str]) -> Dict[str, Any]:
    """Render sidebar controls and return selected configuration."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("🎯 Monitored Target")
        target_options = ["Auto (First Detected)"] + available_targets
        selected_target_option = st.selectbox(
            "Select Person to Monitor",
            options=target_options,
            index=0,
            help="Choose which tracked individual to evaluate for attention and alerts.",
        )
        selected_target = None if selected_target_option == "Auto (First Detected)" else selected_target_option

        st.divider()
        st.subheader("🚨 Alert Thresholds")
        alert_threshold_sec = st.slider(
            "Look-Away Alert Time (seconds)",
            min_value=2.0,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="Duration looking away before triggering an active distraction alert.",
        )

        st.divider()
        st.subheader("🧭 Sensitivity & Gaze")
        yaw_thresh = st.slider("Yaw Threshold (Left/Right °)", min_value=10, max_value=45, value=20, step=1)
        pitch_thresh = st.slider("Pitch Threshold (Up/Down °)", min_value=10, max_value=60, value=40, step=1)
        enable_eye_tracking = st.checkbox("Track Eye Gaze (Iris Direction)", value=True)

        st.divider()
        st.subheader("📹 Camera Device")
        camera_index = st.number_input("Device Index", min_value=0, max_value=10, value=0, step=1)
        backend_name = st.selectbox("Video Backend", options=list(Camera.BACKENDS.keys()), index=0)
        resolution_option = st.selectbox(
            "Resolution",
            options=["640 x 480 (Recommended)", "1280 x 720 (HD)", "320 x 240 (Fast)"],
            index=0,
        )

        if "1280" in resolution_option:
            res_w, res_h = 1280, 720
        elif "320" in resolution_option:
            res_w, res_h = 320, 240
        else:
            res_w, res_h = 640, 480

        confidence_thresh = st.slider("Detection Confidence", min_value=0.2, max_value=0.9, value=0.4, step=0.05)

        st.divider()
        st.subheader("🎨 Overlays")
        show_pose_axis = st.checkbox("3D Orientation Pointer", value=True)
        show_pupils = st.checkbox("Pupil Tracking Dots", value=True)
        show_landmarks = st.checkbox("Face Mesh Landmarks", value=False)
        allow_simulation = st.checkbox("Fallback Test Pattern", value=True)

        st.divider()
        st.markdown("### 📋 System Architecture")
        st.markdown("**Phase:** `Phase 4 - State & Event Management`")
        st.markdown("**Decoupled Core:** `monitoring.py`, `events.py`")

    return {
        "selected_target": selected_target,
        "alert_threshold": alert_threshold_sec,
        "yaw_threshold": yaw_thresh,
        "pitch_threshold": pitch_thresh,
        "enable_eye_tracking": enable_eye_tracking,
        "camera_index": camera_index,
        "backend_name": backend_name,
        "res_w": res_w,
        "res_h": res_h,
        "confidence_thresh": confidence_thresh,
        "show_pose_axis": show_pose_axis,
        "show_pupils": show_pupils,
        "show_landmarks": show_landmarks,
        "allow_simulation": allow_simulation,
    }


def render_event_history(events: List[BehaviourEvent]):
    """Render structured event history table."""
    if not events:
        st.caption("No events recorded yet during this session.")
        return

    data = []
    for ev in events[:15]:  # show last 15 events
        data.append(
            {
                "Time": ev.timestamp,
                "Person": ev.person_id,
                "Event Type": ev.event_type.replace("_", " "),
                "Duration": f"{ev.duration}s" if ev.duration > 0 else "-",
                "Details": ev.details,
            }
        )
    df = pd.DataFrame(data)
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)
