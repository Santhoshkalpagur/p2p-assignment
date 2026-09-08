# 👁️ Face Behaviour Monitor

A real-time, production-grade Computer Vision and Behaviour Analysis application designed to monitor user attention, multi-person presence, 3D head pose orientation (Yaw, Pitch, Roll), and eye gaze direction with an automated look-away timer and alert engine.

Built strictly with a **decoupled, modular architecture** separating computer vision and monitoring logic from the user interface presentation layer.

---

## 🏗️ Architectural Overview

```
Camera Ingestion (core/camera.py)
  ↓
Face Detection & Landmarking (core/face_detection.py)
  ↓
Multi-Person Tracking (core/face_tracking.py)
  ↓
3D Head Pose & Eye Gaze Estimation (core/head_pose.py)
  ↓
Temporal Behaviour & Smoothing Engine (core/behaviour.py)
  ↓
Monitoring State, Timer & Alert Engine (core/monitoring.py, core/events.py)
  ↓
UI Presentation Layer (ui/layout.py, ui/components.py, ui/styles.py -> app.py)
```

---

## 📂 Project Structure

```
face-behaviour-monitor/
│
├── app.py                          # Streamlit application entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Main documentation & setup guide
├── TROUBLESHOOTING_AND_CHALLENGES.md # Complete problem-solution log
│
├── core/                           # Core CV & Business Logic (Zero UI coupling)
│   ├── __init__.py
│   ├── camera.py                   # Camera hardware capture, DirectShow backend & retry
│   ├── face_detection.py           # MediaPipe Tasks FaceLandmarker (478 pts) & YOLO
│   ├── face_tracking.py            # Centroid & IoU Multi-Person Tracker (Person-1, Person-2)
│   ├── head_pose.py                # 3D Head Pose (SolvePnP) & Iris Eye Gaze Estimation
│   ├── behaviour.py                # Attention Decision Fusion, EMA smoothing & Debounce
│   ├── monitoring.py               # Look-Away Timer, Attention Score % & State Engine
│   └── events.py                   # Timestamped Behaviour Event Logger
│
└── ui/                             # Presentation Layer (Easy to modify or replace)
    ├── __init__.py
    ├── styles.py                   # Dark Dashboard CSS, Badges & Alert Animations
    ├── components.py               # Bounding Boxes, 3D Pose Arrows, Pupil Dots & Badges
    └── layout.py                   # Sidebar Controls & Event History Table
```

---

## 🌟 Key Features

1. **Robust Video Capture (`core/camera.py`)**:
   - Windows DirectShow (`CAP_DSHOW`) and Media Foundation (`CAP_MSMF`) backend support.
   - Built-in device scanner to detect all working connected webcam indices.
   - Simulated test pattern fallback for headless/virtual environments.

2. **Face Detection & 478 Landmarks (`core/face_detection.py`)**:
   - Primary: **Google MediaPipe Tasks API (`FaceLandmarker`)** with 478 3D facial mesh points.
   - Secondary: **Ultralytics YOLO** support for person detection.
   - Tertiary: OpenCV Haar Cascade contrast-equalized fallback.

3. **Persistent Multi-Person Tracking (`core/face_tracking.py`)**:
   - Maintains continuous identities (`Person-1`, `Person-2`, etc.) across frames using spatial distance and IoU cost minimization.
   - Tolerates temporary occlusions and brief frame drops (`max_disappeared=25`).

4. **3D Head Orientation (Yaw, Pitch, Roll) (`core/head_pose.py`)**:
   - Solves 3D-2D point correspondence via OpenCV `cv2.solvePnP` on canonical facial anchors.
   - Returns real-time **Yaw** (horizontal turn), **Pitch** (vertical tilt), and **Roll** (head tilt) in degrees.
   - Projects a **3D directional gaze arrow** forward from the nose.
   - Includes **One-Click Neutral Posture Calibration**.

5. **Eye Gaze & Iris Tracking (`core/head_pose.py`)**:
   - Tracks iris centers (#468 & #473) relative to eye corners.
   - Accurately detects when the user's face is toward the camera but eyes are looking far left, right, up, or down.

6. **Behaviour Engine with Smoothing & Debounce (`core/behaviour.py`)**:
   - Fuses Head Pose + Eye Gaze into `Looking Toward` vs `Looking Away`.
   - Exponential Moving Average (EMA) angle smoothing to eliminate webcam jitter.
   - Hysteresis debounce buffer (3–4 consecutive frames) to prevent false triggers from blinking or momentary shifts.

7. **Look-Away Timer, Alert Engine & Event Logger (`core/monitoring.py`, `core/events.py`)**:
   - Real-time look-away timer with configurable threshold (e.g. 5.0 seconds).
   - High-visibility pulsing red alert banner and red bounding box on prolonged distraction.
   - Rolling **Attention Score (0–100%)** tracking attentive vs distracted session time.
   - Timestamped event logger recording `LOOK_AWAY_START`, `LOOK_AWAY_END`, `ATTENTION_ALERT`, and `TARGET_CHANGED`.

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9, 3.10, or 3.11 recommended.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```

---

## ⚙️ Configuration & Sensitivity Controls

All parameters can be tuned in real time via the sidebar:
- **Device Index**: Select your primary webcam (`0`) or external camera (`1`, `2`).
- **Yaw Threshold**: Set horizontal degrees required to trigger looking away (default: `20°`).
- **Pitch Threshold**: Set vertical degrees required to trigger looking away (default: `40°`).
- **Look-Away Alert Time**: Set duration in seconds before triggering an alert (default: `5.0s`).
- **Track Eye Gaze**: Toggle iris tracking on/off.
- **Calibrate Neutral Gaze**: Click to lock your current sitting posture as `0.0°` baseline.

---

## 📄 License & Architecture Compliance

This codebase strictly adheres to the architectural mandate defined in `Instructions.txt`, ensuring business logic determination (**WHAT is happening**) is fully decoupled from presentation (**HOW it is displayed**).
