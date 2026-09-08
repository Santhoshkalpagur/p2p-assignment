"""
app.py - Presentation Layer (Streamlit Dashboard)

Phase 1: Webcam Capture & Live Stream Rendering
Implements the user interface for starting/stopping the live camera feed,
monitoring capture status, and configuring device settings.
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

# Custom CSS for modern dark dashboard theme
st.markdown(
    """
    <style>
    /* Main container styling */
    .main {
        background-color: #0e1117;
        color: #e6edf3;
    }
    
    /* Header card */
    .dashboard-header {
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
    }
    
    .dashboard-title {
        font-size: 28px;
        font-weight: 700;
        color: #f3f4f6;
        margin: 0 0 6px 0;
    }
    
    .dashboard-subtitle {
        font-size: 14px;
        color: #9ca3af;
        margin: 0;
    }

    /* Status badge */
    .status-badge-active {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid #10b981;
        border-radius: 9999px;
        padding: 4px 12px;
        font-size: 13px;
        font-weight: 600;
    }
    
    .status-badge-inactive {
        display: inline-block;
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid #ef4444;
        border-radius: 9999px;
        padding: 4px 12px;
        font-size: 13px;
        font-weight: 600;
    }

    /* Video frame wrapper */
    .video-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state():
    """Initialize session state variables."""
    if "is_running" not in st.session_state:
        st.session_state.is_running = False
    if "fps" not in st.session_state:
        st.session_state.fps = 0.0
    if "frame_count" not in st.session_state:
        st.session_state.frame_count = 0


def main():
    init_session_state()

    # Sidebar Controls & Settings
    with st.sidebar:
        st.header("⚙️ Camera Settings")
        
        camera_index = st.number_input(
            "Device Index",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            help="Index of the video capture device (0 is typically the default integrated webcam).",
        )
        
        resolution_option = st.selectbox(
            "Resolution",
            options=["640 x 480 (Recommended)", "1280 x 720 (HD)", "320 x 240 (Fast)"],
            index=0,
        )
        
        # Parse resolution
        if "1280" in resolution_option:
            res_w, res_h = 1280, 720
        elif "320" in resolution_option:
            res_w, res_h = 320, 240
        else:
            res_w, res_h = 640, 480

        allow_simulation = st.checkbox(
            "Fallback Test Pattern",
            value=True,
            help="Generates an animated test pattern if no physical camera device is accessible.",
        )

        st.divider()
        st.markdown("### 📋 System Info")
        st.markdown("**Phase:** `Phase 1 - Video Ingestion`")
        st.markdown("**Architecture:** Decoupled Core / UI")
        st.markdown(
            "Ready for Phase 2: Face Detection & Tracking module integration."
        )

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

    # Top Control Bar & Metrics
    col_ctrl, col_status, col_fps, col_frames = st.columns([2, 2, 2, 2])

    with col_ctrl:
        if not st.session_state.is_running:
            if st.button("▶️ Start Monitoring", type="primary", use_container_width=True):
                st.session_state.is_running = True
                st.rerun()
        else:
            if st.button("⏹️ Stop Monitoring", type="secondary", use_container_width=True):
                st.session_state.is_running = False
                st.rerun()

    with col_status:
        if st.session_state.is_running:
            st.markdown(
                '<div style="padding-top: 8px;"><span class="status-badge-active">● STREAM ACTIVE</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="padding-top: 8px;"><span class="status-badge-inactive">○ STREAM STOPPED</span></div>',
                unsafe_allow_html=True,
            )

    with col_fps:
        fps_metric_placeholder = st.empty()
        fps_metric_placeholder.metric("Stream FPS", f"{st.session_state.fps:.1f}")

    with col_frames:
        frame_metric_placeholder = st.empty()
        frame_metric_placeholder.metric("Frames Processed", f"{st.session_state.frame_count}")

    st.markdown("---")

    # Video Stream Area
    col_feed, col_info = st.columns([3, 1])

    with col_feed:
        st.subheader("📹 Live Camera Feed")
        video_placeholder = st.empty()
        warning_placeholder = st.empty()

    with col_info:
        st.subheader("📊 Monitoring Overview")
        st.info(
            "**Current Target:** None (Phase 1)\n\n"
            "**Behaviour Status:** Ready\n\n"
            "**Look-Away Timer:** 0.0s\n\n"
            "**Alert State:** Inactive"
        )
        st.caption("Phase 2 will introduce automated multi-face tracking and target selection.")

    # Video Streaming Loop
    if st.session_state.is_running:
        camera = Camera(
            camera_index=camera_index,
            width=res_w,
            height=res_h,
            simulate_if_missing=allow_simulation,
        )

        opened = camera.start()
        if not opened:
            st.session_state.is_running = False
            warning_placeholder.error(
                f"🚨 Camera Error: {camera.last_error or 'Unable to access camera.'}\n\n"
                "Tip: Enable 'Fallback Test Pattern' in the sidebar if running in a virtual or camera-less environment."
            )
            return

        if camera.is_simulated:
            warning_placeholder.warning("⚠️ Running in Simulation Mode (No physical camera detected).")

        # Frame capture loop
        prev_time = time.time()
        frame_counter = 0

        try:
            while st.session_state.is_running:
                success, frame = camera.read_frame(to_rgb=True)
                if not success or frame is None:
                    warning_placeholder.error(f"Error reading frame: {camera.last_error}")
                    break

                # Update frame display
                video_placeholder.image(frame, channels="RGB", use_container_width=True)

                # Update performance metrics
                frame_counter += 1
                curr_time = time.time()
                elapsed = curr_time - prev_time
                if elapsed >= 0.5:
                    current_fps = frame_counter / elapsed
                    fps_metric_placeholder.metric("Stream FPS", f"{current_fps:.1f}")
                    frame_metric_placeholder.metric("Frames Processed", f"{camera._frame_count}")
                    prev_time = curr_time
                    frame_counter = 0

                # Brief sleep to avoid pegging CPU while respecting target FPS
                time.sleep(0.01)

        finally:
            camera.release()
    else:
        video_placeholder.info("👈 Click **Start Monitoring** to begin live video capture.")


if __name__ == "__main__":
    main()
