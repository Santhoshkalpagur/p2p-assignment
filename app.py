"""
app.py - Presentation Layer (Streamlit Dashboard)

Phase 1: Webcam Capture & Live Stream Rendering
Implements the user interface for starting/stopping the live camera feed,
monitoring capture status, diagnosing devices, and configuring settings.
"""

import time
import streamlit as st
from core.camera import Camera

# Page Configuration
st.set_page_config(
    page_title="Face Behaviour Monitor",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern Dark UI Theme Styles
st.markdown(
    """
    <style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    .dashboard-header {
        background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
    }
    
    .dashboard-title {
        font-size: 26px;
        font-weight: 700;
        color: #58a6ff;
        margin: 0 0 6px 0;
    }
    
    .dashboard-subtitle {
        font-size: 14px;
        color: #8b949e;
        margin: 0;
    }

    .status-badge-active {
        display: inline-block;
        background-color: rgba(46, 160, 67, 0.2);
        color: #3fb950;
        border: 1px solid #2ea043;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 600;
    }
    
    .status-badge-inactive {
        display: inline-block;
        background-color: rgba(248, 81, 73, 0.15);
        color: #f85149;
        border: 1px solid #da3633;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state():
    """Initialize session state variables."""
    if "is_running" not in st.session_state:
        st.session_state.is_running = False
    if "detected_cameras" not in st.session_state:
        st.session_state.detected_cameras = None


def main():
    init_session_state()

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Camera & Device Settings")

        # Camera Index
        camera_index = st.number_input(
            "Camera Device Index",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            help="Index 0 is typically the built-in webcam. Index 1 or 2 are external USB cameras.",
        )

        # Windows Backend selection
        backend_name = st.selectbox(
            "Video Backend (Windows)",
            options=list(Camera.BACKENDS.keys()),
            index=0,
            help="DirectShow is the most reliable backend on Windows systems.",
        )

        # Resolution Selection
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

        allow_simulation = st.checkbox(
            "Fallback Test Pattern",
            value=True,
            help="Generates an animated test pattern if camera hardware is busy, blocked, or missing.",
        )

        st.divider()

        # Camera Diagnostic Scan
        st.markdown("### 🔍 Device Diagnostics")
        if st.button("Scan Connected Cameras", use_container_width=True):
            with st.spinner("Scanning camera indices 0-3..."):
                available = Camera.list_available_cameras(max_tested=4)
                st.session_state.detected_cameras = available
                if available:
                    st.success(f"Found active camera(s) at index: {available}")
                else:
                    st.warning("No responsive camera found at indices 0-3. Check privacy permissions or other apps using the webcam.")

        if st.session_state.detected_cameras is not None:
            st.caption(f"Last scan found indices: `{st.session_state.detected_cameras}`")

        st.divider()
        st.markdown("### 📋 System Architecture")
        st.markdown("**Phase:** `Phase 1 - Video Ingestion`")
        st.markdown("**Core Layer:** `core/camera.py` (Decoupled)")
        st.markdown("**UI Layer:** `app.py`")

    # Main Header
    st.markdown(
        """
        <div class="dashboard-header">
            <h1 class="dashboard-title">👁️ Face Behaviour Monitor</h1>
            <p class="dashboard-subtitle">Real-Time Attention & Behaviour Analysis Platform</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Control Bar & Metrics
    col_ctrl, col_status, col_fps, col_frames = st.columns([2.5, 2, 2, 2])

    with col_ctrl:
        is_active = st.toggle("▶️ **Enable Camera Feed**", value=st.session_state.is_running, key="camera_toggle")
        if is_active != st.session_state.is_running:
            st.session_state.is_running = is_active
            st.rerun()

    with col_status:
        if st.session_state.is_running:
            st.markdown(
                '<div style="padding-top: 6px;"><span class="status-badge-active">● STREAM ACTIVE</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="padding-top: 6px;"><span class="status-badge-inactive">○ STREAM STOPPED</span></div>',
                unsafe_allow_html=True,
            )

    with col_fps:
        fps_metric_placeholder = st.empty()
        fps_metric_placeholder.metric("Stream FPS", "0.0")

    with col_frames:
        frame_metric_placeholder = st.empty()
        frame_metric_placeholder.metric("Frames Read", "0")

    st.markdown("---")

    # Main Grid Layout
    col_feed, col_info = st.columns([3, 1])

    with col_feed:
        st.subheader("📹 Live Camera Feed")
        warning_placeholder = st.empty()
        video_placeholder = st.empty()

    with col_info:
        st.subheader("📊 Monitoring State")
        st.info(
            "**Monitored Target:** `None (Phase 1)`\n\n"
            "**Behaviour State:** `Awaiting Phase 2`\n\n"
            "**Look-Away Timer:** `0.0s`\n\n"
            "**Alert Status:** `Inactive`"
        )
        st.caption("Phase 2 will integrate face bounding boxes and automated ID tracking.")

    # Video Capture Loop
    if st.session_state.is_running:
        camera = Camera(
            camera_index=camera_index,
            width=res_w,
            height=res_h,
            backend_name=backend_name,
            simulate_if_missing=allow_simulation,
        )

        opened = camera.start()
        if not opened:
            st.session_state.is_running = False
            warning_placeholder.error(
                f"🚨 **Camera Access Failed**: {camera.last_error}\n\n"
                "**Troubleshooting steps:**\n"
                "1. Make sure no other application (Zoom, Teams, Discord, Skype, Browser) is using the webcam.\n"
                "2. In Windows Settings > Privacy & Security > Camera, check that camera access is enabled.\n"
                "3. Try changing the **Device Index** in the sidebar (e.g. 0, 1, or 2).\n"
                "4. Check the **Fallback Test Pattern** box to test UI rendering without physical camera hardware."
            )
            return

        if camera.is_simulated:
            warning_placeholder.warning(
                "⚠️ **Hardware camera not accessible — Running in Fallback Simulation Mode.**"
            )

        prev_time = time.time()
        fps_frame_count = 0

        try:
            while st.session_state.is_running:
                success, frame = camera.read_frame(to_rgb=True)
                if not success or frame is None:
                    warning_placeholder.error(f"Frame grab failed: {camera.last_error}")
                    break

                # Render video frame
                video_placeholder.image(frame, channels="RGB", use_container_width=True)

                # Compute performance metrics every 0.5 seconds
                fps_frame_count += 1
                now = time.time()
                elapsed = now - prev_time
                if elapsed >= 0.5:
                    current_fps = fps_frame_count / elapsed
                    fps_metric_placeholder.metric("Stream FPS", f"{current_fps:.1f}")
                    frame_metric_placeholder.metric("Frames Read", f"{camera._frame_count}")
                    prev_time = now
                    fps_frame_count = 0

                time.sleep(0.01)

        finally:
            camera.release()
    else:
        video_placeholder.info(
            "👈 Switch on the **Enable Camera Feed** toggle above to start live streaming."
        )


if __name__ == "__main__":
    main()
