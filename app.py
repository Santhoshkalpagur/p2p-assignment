"""
app.py - Presentation Layer (Streamlit Dashboard)

Phase 3: Head Pose Estimation & Behaviour Analysis Engine
Integrates 3D Head Orientation (Yaw, Pitch, Roll), 3D Nose Pointer Vector,
Debounced Behaviour Classification (Looking Toward vs Looking Away), and Neutral Gaze Calibration.
"""

import time
import streamlit as st

from core.camera import Camera
from core.face_detection import FaceDetector, MEDIAPIPE_TASKS_AVAILABLE, YOLO_AVAILABLE
from core.face_tracking import FaceTracker
from core.head_pose import HeadPoseEstimator
from core.behaviour import BehaviourEngine, BehaviourState
from ui.components import draw_tracked_faces_overlay
from ui.styles import inject_custom_css

# Page Configuration
st.set_page_config(
    page_title="Face Behaviour Monitor",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def get_or_create_camera(camera_index: int, width: int, height: int, backend_name: str, allow_sim: bool) -> Camera:
    """Get active camera instance from session state or initialize a new one."""
    current_cam = st.session_state.get("active_camera")
    needs_new = (
        current_cam is None
        or not current_cam.is_opened
        or current_cam.camera_index != camera_index
        or current_cam.width != width
        or current_cam.height != height
        or current_cam.backend_name != backend_name
    )

    if needs_new:
        if current_cam is not None:
            try:
                current_cam.release()
            except Exception:
                pass
        current_cam = Camera(
            camera_index=camera_index,
            width=width,
            height=height,
            backend_name=backend_name,
            simulate_if_missing=allow_sim,
        )
        current_cam.start(retries=3, retry_delay=0.1)
        st.session_state.active_camera = current_cam

    return current_cam


def get_or_create_detector(use_yolo: bool, confidence: float) -> FaceDetector:
    """Get or create detector instance."""
    detector = st.session_state.get("active_detector")
    if detector is None or detector.use_yolo != use_yolo or abs(detector.min_confidence - confidence) > 0.01:
        detector = FaceDetector(min_detection_confidence=confidence, use_yolo=use_yolo)
        st.session_state.active_detector = detector
    return detector


def get_or_create_tracker() -> FaceTracker:
    """Get or create tracker instance."""
    if "active_tracker" not in st.session_state or st.session_state.active_tracker is None:
        st.session_state.active_tracker = FaceTracker(max_disappeared=25, max_distance=150.0)
    return st.session_state.active_tracker


def get_or_create_head_pose_estimator() -> HeadPoseEstimator:
    """Get or create head pose estimator instance."""
    if "active_pose_estimator" not in st.session_state or st.session_state.active_pose_estimator is None:
        st.session_state.active_pose_estimator = HeadPoseEstimator()
    return st.session_state.active_pose_estimator


def get_or_create_behaviour_engine(yaw_thresh: float, pitch_thresh: float) -> BehaviourEngine:
    """Get or create behaviour engine."""
    engine = st.session_state.get("active_behaviour_engine")
    if engine is None or abs(engine.yaw_threshold - yaw_thresh) > 0.5 or abs(engine.pitch_threshold - pitch_thresh) > 0.5:
        engine = BehaviourEngine(yaw_threshold=yaw_thresh, pitch_threshold=pitch_thresh, debounce_frames=3)
        st.session_state.active_behaviour_engine = engine
    return engine


def main():
    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("📹 Camera Settings")
        camera_index = st.number_input("Device Index", min_value=0, max_value=10, value=0, step=1)
        backend_name = st.selectbox("Video Backend (Windows)", options=list(Camera.BACKENDS.keys()), index=0)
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

        st.divider()
        st.subheader("🧭 Behaviour Sensitivity")
        yaw_thresh = st.slider(
            "Yaw Threshold (Left / Right °)",
            min_value=10,
            max_value=45,
            value=20,
            step=1,
            help="Degrees turned horizontally to trigger Looking Away.",
        )
        pitch_thresh = st.slider(
            "Pitch Threshold (Up / Down °)",
            min_value=10,
            max_value=40,
            value=18,
            step=1,
            help="Degrees tilted vertically to trigger Looking Away.",
        )

        confidence_thresh = st.slider("Detection Confidence", min_value=0.2, max_value=0.9, value=0.4, step=0.05)

        pose_estimator = get_or_create_head_pose_estimator()
        if st.button("🎯 Calibrate Neutral Gaze", use_container_width=True, help="Set current posture as 0.0°"):
            last_pose = st.session_state.get("latest_raw_pose")
            if last_pose is not None:
                pose_estimator.calibrate(last_pose)
                st.success("Calibrated neutral orientation to current view!")
            else:
                st.info("Start camera stream first to calibrate posture.")

        if st.button("🔄 Reset Calibration", use_container_width=True):
            pose_estimator.reset_calibration()
            st.info("Calibration reset to default.")

        st.divider()
        st.subheader("🎨 Visual Overlays")
        show_pose_axis = st.checkbox("Show 3D Orientation Pointer", value=True, help="Draws 3D directional arrow from the nose.")
        show_landmarks = st.checkbox("Show Face Mesh Landmarks", value=False, help="Draws landmark dots.")
        allow_simulation = st.checkbox("Fallback Test Pattern", value=True)

        st.divider()
        st.markdown("### 📋 System Info")
        st.markdown("**Phase:** `Phase 3 - Head Pose & Behaviour`")
        st.markdown("**Core Modules:** `head_pose.py`, `behaviour.py`")

    # Main Header
    st.markdown(
        """
        <div class="dashboard-header">
            <h1 class="dashboard-title">👁️ Face Behaviour Monitor</h1>
            <p class="dashboard-subtitle">Real-Time Head Pose Estimation & Attention Behaviour Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Control Bar & Metrics
    col_ctrl, col_status, col_people, col_fps = st.columns([2.5, 2, 2, 2])

    with col_ctrl:
        is_stream_enabled = st.toggle("▶️ **Enable Camera Feed**", key="stream_toggle_state")

    with col_status:
        if is_stream_enabled:
            st.markdown(
                '<div style="padding-top: 6px;"><span class="status-badge-active">● STREAM ACTIVE</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="padding-top: 6px;"><span class="status-badge-inactive">○ STREAM STOPPED</span></div>',
                unsafe_allow_html=True,
            )

    with col_people:
        people_metric_placeholder = st.empty()
        people_metric_placeholder.metric("People in View", "0")

    with col_fps:
        fps_metric_placeholder = st.empty()
        fps_metric_placeholder.metric("Processing FPS", "0.0")

    st.markdown("---")

    # Main Layout
    col_feed, col_info = st.columns([3, 1])

    with col_feed:
        st.subheader("📹 Live Video Stream & 3D Pose Tracker")
        warning_placeholder = st.empty()
        video_placeholder = st.empty()

    with col_info:
        st.subheader("📊 Monitoring Overview")
        state_placeholder = st.empty()
        state_placeholder.markdown(
            """
            <div class="info-card">
                <b>Target:</b> <code>None</code><br>
                <b>Behaviour:</b> <code>Ready</code><br>
                <b>Alert Status:</b> <span style="color:#3fb950">Normal</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("🧭 Head Orientation (Target)")
        yaw_metric_ph = st.empty()
        pitch_metric_ph = st.empty()
        roll_metric_ph = st.empty()

    # Stream Execution
    if is_stream_enabled:
        camera = get_or_create_camera(
            camera_index=camera_index,
            width=res_w,
            height=res_h,
            backend_name=backend_name,
            allow_sim=allow_simulation,
        )

        if not camera.is_opened:
            warning_placeholder.error(f"🚨 **Camera Access Failed**: {camera.last_error}")
            return

        if camera.is_simulated:
            warning_placeholder.warning("⚠️ **Running in Fallback Simulation Mode.**")

        detector = get_or_create_detector(use_yolo=False, confidence=confidence_thresh)
        tracker = get_or_create_tracker()
        pose_estimator = get_or_create_head_pose_estimator()
        behaviour_engine = get_or_create_behaviour_engine(yaw_thresh=yaw_thresh, pitch_thresh=pitch_thresh)

        prev_time = time.time()
        fps_counter = 0

        # Continuous streaming loop
        while st.session_state.get("stream_toggle_state", False):
            success, frame = camera.read_frame(to_rgb=True)
            if not success or frame is None:
                time.sleep(0.02)
                continue

            # 1. Detection
            detected_faces = detector.detect(frame)

            # 2. Tracking
            tracked_faces = tracker.update(detected_faces)

            # 3. Head Pose & Behaviour Analysis
            poses_map = {}
            behaviour_map = {}

            for face in tracked_faces:
                if face.landmarks is not None:
                    pose = pose_estimator.estimate(face.landmarks, frame.shape)
                    if pose is not None:
                        poses_map[face.person_id] = pose
                        st.session_state.latest_raw_pose = pose

                beh_info = behaviour_engine.update(face.person_id, poses_map.get(face.person_id))
                behaviour_map[face.person_id] = beh_info

            # Primary Target
            active_ids = [f.person_id for f in tracked_faces]
            selected_target = active_ids[0] if active_ids else None

            # 4. Draw Overlay
            annotated_frame = draw_tracked_faces_overlay(
                frame_rgb=frame,
                tracked_faces=tracked_faces,
                monitored_person_id=selected_target,
                behaviour_map=behaviour_map,
                poses_map=poses_map,
                draw_landmarks=show_landmarks,
                draw_head_pose_axis=show_pose_axis,
            )

            # Render
            video_placeholder.image(annotated_frame, channels="RGB", use_container_width=True)

            # Metrics
            fps_counter += 1
            now = time.time()
            elapsed = now - prev_time
            if elapsed >= 0.35:
                current_fps = fps_counter / elapsed
                fps_metric_placeholder.metric("Processing FPS", f"{current_fps:.1f}")
                people_metric_placeholder.metric("People in View", f"{len(tracked_faces)}")

                # Target Info
                target_label = selected_target if selected_target else "None"
                target_beh = behaviour_map.get(selected_target) if selected_target else None

                if target_beh:
                    state_text = target_beh.state
                    is_away = (state_text == BehaviourState.LOOKING_AWAY)
                    state_color = "#f85149" if is_away else "#3fb950"

                    yaw_metric_ph.metric("Yaw (Horizontal)", f"{target_beh.smoothed_yaw:+.1f}°")
                    pitch_metric_ph.metric("Pitch (Vertical)", f"{target_beh.smoothed_pitch:+.1f}°")
                    roll_metric_ph.metric("Roll (Tilt)", f"{target_beh.smoothed_roll:+.1f}°")
                else:
                    state_text = "No Target"
                    state_color = "#8b949e"
                    yaw_metric_ph.metric("Yaw (Horizontal)", "0.0°")
                    pitch_metric_ph.metric("Pitch (Vertical)", "0.0°")
                    roll_metric_ph.metric("Roll (Tilt)", "0.0°")

                state_placeholder.markdown(
                    f"""
                    <div class="info-card">
                        <b>Monitored Target:</b> <code class="target-tag-monitored">{target_label}</code><br>
                        <b>Behaviour:</b> <span style="color:{state_color}; font-weight:700;">{state_text}</span><br>
                        <b>Active Tracks:</b> <code>{', '.join(active_ids) if active_ids else 'None'}</code><br>
                        <b>Alert Status:</b> <span style="color:{state_color}; font-weight:600;">{('Look-Away Active' if target_beh and target_beh.state == BehaviourState.LOOKING_AWAY else 'Normal')}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                prev_time = now
                fps_counter = 0

            time.sleep(0.01)

    else:
        # Release cleanly when toggle is switched off
        if "active_camera" in st.session_state and st.session_state.active_camera is not None:
            st.session_state.active_camera.release()
            st.session_state.active_camera = None
        if "active_tracker" in st.session_state and st.session_state.active_tracker is not None:
            st.session_state.active_tracker.reset()
        if "active_behaviour_engine" in st.session_state and st.session_state.active_behaviour_engine is not None:
            st.session_state.active_behaviour_engine.reset()

        video_placeholder.info("👈 Switch on **Enable Camera Feed** above to start live behaviour tracking.")


if __name__ == "__main__":
    main()
