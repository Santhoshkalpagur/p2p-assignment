"""
app.py - Presentation Layer (Streamlit Dashboard)

Full Phased Architecture:
1. Camera Ingestion (core.camera)
2. Face Detection & Landmarking (core.face_detection)
3. Multi-Person Tracking (core.face_tracking)
4. 3D Head Pose & Eye Gaze Estimation (core.head_pose)
5. Temporal Behaviour Classification (core.behaviour)
6. State & Alert Management Engine (core.monitoring, core.events)
7. Modular UI Presentation (ui.layout, ui.components, ui.styles)
"""

import time
import streamlit as st

from core.camera import Camera
from core.face_detection import FaceDetector
from core.face_tracking import FaceTracker
from core.head_pose import HeadPoseEstimator
from core.behaviour import BehaviourEngine, BehaviourState
from core.monitoring import MonitoringEngine, MonitoringState
from core.events import EventManager
from ui.components import draw_tracked_faces_overlay
from ui.layout import render_header, render_sidebar, render_event_history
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


def get_or_create_detector(confidence: float) -> FaceDetector:
    detector = st.session_state.get("active_detector")
    if detector is None or abs(detector.min_confidence - confidence) > 0.01:
        detector = FaceDetector(min_detection_confidence=confidence, use_yolo=False)
        st.session_state.active_detector = detector
    return detector


def get_or_create_tracker() -> FaceTracker:
    if "active_tracker" not in st.session_state or st.session_state.active_tracker is None:
        st.session_state.active_tracker = FaceTracker(max_disappeared=25, max_distance=150.0)
    return st.session_state.active_tracker


def get_or_create_head_pose_estimator() -> HeadPoseEstimator:
    if "active_pose_estimator" not in st.session_state or st.session_state.active_pose_estimator is None:
        st.session_state.active_pose_estimator = HeadPoseEstimator()
    return st.session_state.active_pose_estimator


def get_or_create_behaviour_engine(yaw_thresh: float, pitch_thresh: float, enable_gaze: bool) -> BehaviourEngine:
    engine = st.session_state.get("active_behaviour_engine")
    if (
        engine is None
        or abs(engine.yaw_threshold - yaw_thresh) > 0.5
        or abs(engine.pitch_threshold - pitch_thresh) > 0.5
        or engine.enable_eye_gaze != enable_gaze
    ):
        engine = BehaviourEngine(
            yaw_threshold=yaw_thresh,
            pitch_threshold=pitch_thresh,
            enable_eye_gaze=enable_gaze,
            debounce_frames=3,
        )
        st.session_state.active_behaviour_engine = engine
    return engine


def get_or_create_monitoring_engine(alert_threshold: float) -> MonitoringEngine:
    engine = st.session_state.get("active_monitoring_engine")
    if engine is None or abs(engine.alert_threshold - alert_threshold) > 0.2:
        event_mgr = st.session_state.get("active_event_manager", EventManager())
        st.session_state.active_event_manager = event_mgr
        engine = MonitoringEngine(alert_threshold=alert_threshold, event_manager=event_mgr)
        st.session_state.active_monitoring_engine = engine
    return engine


def main():
    tracker = get_or_create_tracker()
    active_targets = tracker.active_person_ids

    # 1. Render Sidebar & Collect Settings
    config = render_sidebar(available_targets=active_targets)

    # 2. Render Header
    render_header()

    # 3. Top Metrics & Controls
    col_ctrl, col_score, col_status, col_people, col_fps = st.columns([2.2, 1.8, 2.0, 1.8, 1.8])

    with col_ctrl:
        is_stream_enabled = st.toggle("▶️ **Enable Camera Feed**", key="stream_toggle_state")

    with col_score:
        score_placeholder = st.empty()
        score_placeholder.metric("Attention Score", "100.0%")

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

    # 4. Main Monitoring Layout
    col_feed, col_info = st.columns([3, 1.2])

    with col_feed:
        st.subheader("📹 Live Video Stream & Real-Time Analytics")
        alert_banner_placeholder = st.empty()
        warning_placeholder = st.empty()
        video_placeholder = st.empty()

    with col_info:
        st.subheader("📊 Monitoring Overview")
        state_placeholder = st.empty()
        timer_progress_placeholder = st.empty()

        st.subheader("🧭 Target Orientation")
        yaw_metric_ph = st.empty()
        pitch_metric_ph = st.empty()
        gaze_metric_ph = st.empty()

    st.markdown("---")
    st.subheader("📜 Real-Time Behaviour Event History")
    events_placeholder = st.empty()

    # 5. Continuous Stream Execution Loop
    if is_stream_enabled:
        camera = get_or_create_camera(
            camera_index=config["camera_index"],
            width=config["res_w"],
            height=config["res_h"],
            backend_name=config["backend_name"],
            allow_sim=config["allow_simulation"],
        )

        if not camera.is_opened:
            warning_placeholder.error(f"🚨 **Camera Access Failed**: {camera.last_error}")
            return

        if camera.is_simulated:
            warning_placeholder.warning("⚠️ **Running in Fallback Simulation Mode.**")

        detector = get_or_create_detector(confidence=config["confidence_thresh"])
        pose_estimator = get_or_create_head_pose_estimator()
        behaviour_engine = get_or_create_behaviour_engine(
            yaw_thresh=config["yaw_threshold"],
            pitch_thresh=config["pitch_threshold"],
            enable_gaze=config["enable_eye_tracking"],
        )
        monitoring_engine = get_or_create_monitoring_engine(alert_threshold=config["alert_threshold"])

        # Update explicitly selected target if set
        if config["selected_target"]:
            monitoring_engine.set_target(config["selected_target"])

        prev_time = time.time()
        fps_counter = 0

        while st.session_state.get("stream_toggle_state", False):
            success, frame = camera.read_frame(to_rgb=True)
            if not success or frame is None:
                time.sleep(0.02)
                continue

            # Step 1: Face Detection
            detected_faces = detector.detect(frame)

            # Step 2: Multi-Person Tracking
            tracked_faces = tracker.update(detected_faces)
            active_ids = [f.person_id for f in tracked_faces]

            # Step 3: Head Pose & Eye Gaze Analysis
            poses_map = {}
            gaze_map = {}
            behaviour_map = {}

            for face in tracked_faces:
                if face.landmarks is not None:
                    pose = pose_estimator.estimate(face.landmarks, frame.shape)
                    gaze = pose_estimator.estimate_eye_gaze(face.landmarks)
                    if pose is not None:
                        poses_map[face.person_id] = pose
                    gaze_map[face.person_id] = gaze

                beh_info = behaviour_engine.update(
                    face.person_id,
                    poses_map.get(face.person_id),
                    gaze_map.get(face.person_id),
                )
                behaviour_map[face.person_id] = beh_info

            # Step 4: Monitoring State Engine (Timers, Alerts, Transitions)
            mon_state: MonitoringState = monitoring_engine.update(
                active_person_ids=active_ids,
                behaviour_map=behaviour_map,
            )

            # Step 5: Render Annotated Overlays
            annotated_frame = draw_tracked_faces_overlay(
                frame_rgb=frame,
                tracked_faces=tracked_faces,
                monitored_person_id=mon_state.monitored_person_id,
                behaviour_map=behaviour_map,
                poses_map=poses_map,
                gaze_map=gaze_map,
                draw_landmarks=config["show_landmarks"],
                draw_head_pose_axis=config["show_pose_axis"],
                draw_pupil_tracker=config["show_pupils"],
            )

            # Render video
            try:
                video_placeholder.image(annotated_frame, channels="RGB", width="stretch")
            except TypeError:
                video_placeholder.image(annotated_frame, channels="RGB", use_container_width=True)

            # Step 6: Alert Banner & Status updates
            if mon_state.alert_active:
                alert_banner_placeholder.error(
                    f"⚠️ **ATTENTION ALERT**: {mon_state.monitored_person_id} has been looking away for "
                    f"**{mon_state.look_away_duration:.1f}s** ({mon_state.behaviour_reason})!"
                )
            else:
                alert_banner_placeholder.empty()

            # Live Metrics Update
            fps_counter += 1
            now = time.time()
            elapsed = now - prev_time
            if elapsed >= 0.35:
                current_fps = fps_counter / elapsed
                fps_metric_placeholder.metric("Processing FPS", f"{current_fps:.1f}")
                people_metric_placeholder.metric("People in View", f"{len(tracked_faces)}")
                score_placeholder.metric("Attention Score", f"{mon_state.attention_percentage:.1f}%")

                target_id = mon_state.monitored_person_id or "None"
                target_beh = behaviour_map.get(target_id)
                is_away = (mon_state.current_behaviour == BehaviourState.LOOKING_AWAY)
                state_color = "#f85149" if is_away else "#3fb950"

                if target_beh:
                    yaw_metric_ph.metric("Yaw (Head Turn)", f"{target_beh.smoothed_yaw:+.1f}°")
                    pitch_metric_ph.metric("Pitch (Head Tilt)", f"{target_beh.smoothed_pitch:+.1f}°")
                    gaze_metric_ph.metric("Eye Gaze", f"{target_beh.gaze_direction}")
                else:
                    yaw_metric_ph.metric("Yaw (Head Turn)", "0.0°")
                    pitch_metric_ph.metric("Pitch (Head Tilt)", "0.0°")
                    gaze_metric_ph.metric("Eye Gaze", "N/A")

                # Timer progress
                timer_ratio = min(1.0, mon_state.look_away_duration / max(0.1, mon_state.alert_threshold))
                timer_progress_placeholder.progress(
                    timer_ratio,
                    text=f"Look-Away Timer: {mon_state.look_away_duration:.1f}s / {mon_state.alert_threshold:.1f}s",
                )

                # State card
                card_class = "alert-card-active" if mon_state.alert_active else "info-card"
                state_placeholder.markdown(
                    f"""
                    <div class="{card_class}">
                        <b>Monitored Target:</b> <code class="target-tag-monitored">{target_id}</code><br>
                        <b>Attention State:</b> <span style="color:{state_color}; font-weight:700;">{mon_state.current_behaviour}</span><br>
                        <b>Reason:</b> <code>{mon_state.behaviour_reason}</code><br>
                        <b>Active Tracks:</b> <code>{', '.join(active_ids) if active_ids else 'None'}</code><br>
                        <b>Alert Status:</b> <span style="color:{state_color}; font-weight:700;">{('🚨 ALERT ACTIVE' if mon_state.alert_active else 'Normal')}</span><br>
                        <b>Attentive Time:</b> <code>{mon_state.total_toward_seconds:.1f}s</code> | <b>Distracted:</b> <code>{mon_state.total_away_seconds:.1f}s</code>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Render event table
                with events_placeholder.container():
                    render_event_history(mon_state.event_history)

                prev_time = now
                fps_counter = 0

            time.sleep(0.01)

    else:
        # Shutdown cleanly
        if "active_camera" in st.session_state and st.session_state.active_camera is not None:
            st.session_state.active_camera.release()
            st.session_state.active_camera = None
        if "active_tracker" in st.session_state and st.session_state.active_tracker is not None:
            st.session_state.active_tracker.reset()
        if "active_behaviour_engine" in st.session_state and st.session_state.active_behaviour_engine is not None:
            st.session_state.active_behaviour_engine.reset()

        video_placeholder.info("👈 Switch on **Enable Camera Feed** above to start live monitoring.")
        with events_placeholder.container():
            render_event_history([])


if __name__ == "__main__":
    main()
