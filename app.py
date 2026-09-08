"""
app.py - Presentation Layer (Streamlit Dashboard)

Phase 2: Face Detection & Multi-Person Tracking
Seamless real-time video stream that stays alive when adjusting sidebar options.
"""

import time
import streamlit as st

from core.camera import Camera
from core.face_detection import FaceDetector, MEDIAPIPE_TASKS_AVAILABLE, YOLO_AVAILABLE
from core.face_tracking import FaceTracker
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
    
    # Re-initialize only if device index or resolution or backend changed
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


def main():
    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Camera & Model Settings")

        camera_index = st.number_input(
            "Camera Device Index",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            help="Index 0 is typically the built-in webcam.",
        )

        backend_name = st.selectbox(
            "Video Backend (Windows)",
            options=list(Camera.BACKENDS.keys()),
            index=0,
            help="DirectShow is recommended for Windows webcams.",
        )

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

        model_options = ["MediaPipe Tasks (FaceLandmarker)"]
        if YOLO_AVAILABLE:
            model_options.append("YOLOv8 (Ultralytics)")
        model_options.append("Auto / Default")

        selected_model_choice = st.selectbox(
            "Detection & Landmarking Engine",
            options=model_options,
            index=0,
        )
        use_yolo = "YOLO" in selected_model_choice

        confidence_thresh = st.slider(
            "Detection Confidence",
            min_value=0.2,
            max_value=0.9,
            value=0.4,
            step=0.05,
        )

        show_landmarks = st.checkbox(
            "Show Face Mesh Landmarks (468 pts)",
            value=True,
            help="Visualizes green landmark dots across the face.",
        )

        allow_simulation = st.checkbox(
            "Fallback Test Pattern",
            value=True,
            help="Generates an animated test pattern if camera hardware is busy or missing.",
        )

        st.divider()

        # Engine Status
        st.markdown("### 🧠 Backend Status")
        if MEDIAPIPE_TASKS_AVAILABLE:
            st.success("● MediaPipe Tasks API Active")
        else:
            st.warning("⚠️ MediaPipe Tasks not loaded")

        if YOLO_AVAILABLE:
            st.info("● Ultralytics YOLO Available")

        st.divider()

        st.markdown("### 🔍 Device Diagnostics")
        if st.button("Scan Connected Cameras", use_container_width=True):
            with st.spinner("Scanning camera indices 0-3..."):
                available = Camera.list_available_cameras(max_tested=4)
                if available:
                    st.success(f"Found active camera(s) at index: {available}")
                else:
                    st.warning("No responsive camera found at indices 0-3.")

    # Main Header
    st.markdown(
        """
        <div class="dashboard-header">
            <h1 class="dashboard-title">👁️ Face Behaviour Monitor</h1>
            <p class="dashboard-subtitle">Real-Time Multi-Person Tracking & Behaviour Analysis Platform</p>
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
        st.subheader("📹 Live Video Stream & Face Tracker")
        warning_placeholder = st.empty()
        video_placeholder = st.empty()

    with col_info:
        st.subheader("📊 Monitoring State")
        state_placeholder = st.empty()
        state_placeholder.markdown(
            """
            <div class="info-card">
                <b>Target:</b> <code>None</code><br>
                <b>Detected Faces:</b> <code>0</code><br>
                <b>Behaviour:</b> <code>Awaiting Phase 3</code><br>
                <b>Alert Status:</b> <span style="color:#3fb950">Normal</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
            warning_placeholder.error(
                f"🚨 **Camera Access Failed**: {camera.last_error}\n\n"
                "Please check camera permissions or enable 'Fallback Test Pattern' in sidebar."
            )
            return

        if camera.is_simulated:
            warning_placeholder.warning("⚠️ **Running in Fallback Simulation Mode.**")

        detector = get_or_create_detector(use_yolo=use_yolo, confidence=confidence_thresh)
        tracker = get_or_create_tracker()

        prev_time = time.time()
        fps_counter = 0

        # Frame loop
        while st.session_state.get("stream_toggle_state", False):
            success, frame = camera.read_frame(to_rgb=True)
            if not success or frame is None:
                time.sleep(0.02)
                continue

            # 1. Detection & Landmarking
            detected_faces = detector.detect(frame)

            # 2. Tracking
            tracked_faces = tracker.update(detected_faces)

            # Primary Target
            active_ids = [f.person_id for f in tracked_faces]
            selected_target = active_ids[0] if active_ids else None

            # 3. Annotated Frame
            annotated_frame = draw_tracked_faces_overlay(
                frame_rgb=frame,
                tracked_faces=tracked_faces,
                monitored_person_id=selected_target,
                draw_landmarks=show_landmarks,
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

                target_label = selected_target if selected_target else "None"
                state_placeholder.markdown(
                    f"""
                    <div class="info-card">
                        <b>Monitored Target:</b> <code class="target-tag-monitored">{target_label}</code><br>
                        <b>Active Tracks:</b> <code>{', '.join(active_ids) if active_ids else 'None'}</code><br>
                        <b>Engine:</b> <code>{detector.active_backend_name}</code><br>
                        <b>Detections in Frame:</b> <code>{len(detected_faces)}</code><br>
                        <b>Alert Status:</b> <span style="color:#3fb950">Normal</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                prev_time = now
                fps_counter = 0

            time.sleep(0.01)

    else:
        # If turned off, release camera cleanly
        if "active_camera" in st.session_state and st.session_state.active_camera is not None:
            st.session_state.active_camera.release()
            st.session_state.active_camera = None
        if "active_tracker" in st.session_state and st.session_state.active_tracker is not None:
            st.session_state.active_tracker.reset()

        video_placeholder.info("👈 Switch on **Enable Camera Feed** above to start live face tracking.")


if __name__ == "__main__":
    main()
