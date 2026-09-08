# Face Behaviour Monitor - Phase 1

Real-time attention and behaviour monitoring application with a clean, decoupled architecture separating computer-vision pipelines from UI presentation.

---

## 🏗️ Architecture & Design Principles

Per the project specification in `Instructions.txt`, the application strictly separates core computer-vision logic from UI presentation:

```
Camera (core/camera.py)
  ↓
[Future: Face Detection & Tracking]
  ↓
[Future: Head Pose & Behaviour Engine]
  ↓
Monitoring State
  ↓
UI / Streamlit (app.py)
```

### Module Responsibilities:
- **`core/camera.py`**: Encapsulates camera hardware management (`OpenCV VideoCapture`), resolution configuration, error handling, clean resource release, and simulated fallback frame generation.
- **`app.py`**: Streamlit presentation layer. Renders the live stream, exposes device selection and start/stop controls, and displays live metrics (FPS, frames, stream status).

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Application
```bash
streamlit run app.py
```

---

## ⚙️ Features in Phase 1

- **Webcam Ingestion**: Direct hardware video capture via OpenCV with DirectShow fallback on Windows.
- **Start / Stop Controls**: Clean session-state-driven stream start and graceful release.
- **Configurable Settings**: Sidebar controls for Camera Device Index (0, 1, 2...) and Resolution presets (640x480, 1280x720, 320x240).
- **Live Stream Diagnostics**: Real-time FPS computation, frame counters, and stream state badges.
- **Hardware Fallback Mode**: Optional animated test pattern fallback if running on headless systems or virtual machines without a physical webcam.

---

## 🗺️ Roadmap (Upcoming Phases)

- **Phase 2: Multi-Face Detection & Tracking** (`core/face_detection.py`, `core/face_tracking.py`)
- **Phase 3: Head Pose Estimation & Behaviour Analysis** (`core/head_pose.py`, `core/behaviour.py`)
- **Phase 4: State Management & Look-Away Alert Engine** (`core/monitoring.py`, `core/events.py`)
- **Phase 5: UI Modularization & Dashboard Styling** (`ui/layout.py`, `ui/components.py`, `ui/styles.py`)
