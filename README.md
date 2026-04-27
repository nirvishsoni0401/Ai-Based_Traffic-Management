# 🚦 Smart Traffic Monitoring System

A **production-ready, real-time AI traffic monitoring system** with:
- YOLOv8n vehicle detection
- Custom model (best.pt) number plate detection
- Tesseract OCR pipeline
- ByteTrack multi-object tracking
- Intelligent adaptive traffic signal control
- Emergency vehicle priority override
- Red-light violation detection + MongoDB logging
- 4-lane live dashboard (FastAPI + WebSocket)

---

## 📁 Project Structure

```
smart_traffic/
├── models/
│   ├── yolov8n.pt          ← vehicle detection
│   └── best.pt             ← number plate detection
├── detection/
│   └── vehicle_detector.py ← YOLOv8n wrapper
├── plate_detection/
│   └── plate_detector.py   ← best.pt plate localisation
├── ocr/
│   └── plate_ocr.py        ← Tesseract OCR + preprocessing
├── tracking/
│   └── tracker.py          ← ByteTrack per-lane
├── counting/
│   └── vehicle_counter.py  ← Line-crossing logic
├── signal_control/
│   └── signal_controller.py← Adaptive signal timing
├── emergency/
│   └── emergency_handler.py← Emergency vehicle override
├── violation/
│   └── violation_detector.py← Red-light violation capture
├── database/
│   └── mongo_client.py     ← MongoDB Atlas (async/Motor)
├── pipeline/
│   └── lane_pipeline.py    ← Per-lane thread orchestrator
├── api/
│   └── server.py           ← FastAPI + WebSocket backend
├── dashboard/
│   ├── templates/index.html← 4-lane live dashboard
│   └── static/
│       ├── css/dashboard.css
│       └── js/dashboard.js
├── utils/
│   ├── logger.py
│   └── frame_utils.py
├── main.py                 ← Entry point
├── config.py               ← Central config (reads .env)
├── requirements.txt
├── setup.sh
└── .env.example
```

---

## 🚀 Quick Start

### 1. Setup

```bash
cd smart_traffic
bash setup.sh
```

This installs:
- Tesseract OCR (system)
- All Python packages

### 2. Configure

```bash
cp .env.example .env
nano .env          # edit video sources and MongoDB URI
```

Key settings in `.env`:
```env
# Video sources (webcam index or file path or RTSP URL)
LANE_0_SOURCE=0
LANE_1_SOURCE=sample_videos/traffic.mp4
LANE_1_SOURCE=rtsp://192.168.1.100/stream

# MongoDB Atlas (optional — violations still captured to disk without it)
MONGO_URI=mongodb+srv://user:password@cluster.mongodb.net/

# Performance
FRAME_SKIP=2        # process every 2nd frame
DEVICE=auto         # auto-detects CUDA/MPS/CPU
```

### 3. Run

```bash
python main.py
```

Open **http://localhost:8000** — you'll see the live dashboard.

---

## 🏗 Architecture

```
                    ┌─────────────────────────────────────────┐
                    │         Main Thread (asyncio)            │
                    │  FastAPI + WebSocket + Violation Logger  │
                    └──────────────┬──────────────────────────┘
                                   │ reads shared state
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
  ┌───────▼───────┐       ┌───────▼───────┐       ┌───────▼───────┐
  │  Lane 0 Thread│       │  Lane 1 Thread│  ...  │  Lane 3 Thread│
  │               │       │               │       │               │
  │ VideoCapture  │       │ VideoCapture  │       │ VideoCapture  │
  │ VehicleDetect │       │ VehicleDetect │       │ VehicleDetect │
  │ PlateDetect   │       │ PlateDetect   │       │ PlateDetect   │
  │ OCR           │       │ OCR           │       │ OCR           │
  │ ByteTracker   │       │ ByteTracker   │       │ ByteTracker   │
  │ Counter       │       │ Counter       │       │ Counter       │
  │ ViolationDet  │       │ ViolationDet  │       │ ViolationDet  │
  └───────────────┘       └───────────────┘       └───────────────┘
          │                        │                        │
          └────────────────────────┼────────────────────────┘
                                   │ violation events
                          ┌────────▼────────┐
                          │  Signal Thread   │
                          │ SignalController │   ← adaptive timing
                          │ EmergencyHandler │   ← override logic
                          └────────┬────────┘
                                   │
                          ┌────────▼────────┐
                          │  MongoDB Atlas   │
                          │ (async Motor)    │
                          └─────────────────┘
```

---

## 🚦 Traffic Signal Logic

| Vehicles in lane | Green duration |
|-----------------|---------------|
| 0–7             | 10 seconds     |
| 8–15            | 15 seconds     |
| 16–23           | 20 seconds     |
| 24–31           | 25 seconds     |
| 32–39           | 30 seconds     |
| 40+             | 40 seconds (max) |

**Anti-starvation**: any lane waiting ≥ 2 cycles gets priority.

---

## 🚑 Emergency Override

When an ambulance/fire truck is detected in any lane:
1. That lane immediately goes **GREEN**
2. All other lanes go **RED**
3. Red-light violation detection suppressed for 5 seconds
4. Override clears when vehicle leaves frame or after 30s timeout

---

## 🗄 MongoDB Schema

**Collection: violations**
```json
{
  "vehicle_id": 42,
  "number_plate": "MH12AB1234",
  "timestamp": 1714123456.789,
  "lane_id": 2,
  "violation_type": "red_light",
  "image_path": "captures/violation_lane2_vid42_1714123456.jpg",
  "image_b64": "<base64 JPEG>",
  "confidence": 0.87,
  "created_at": "2024-04-26T10:24:16Z"
}
```

---

## 🌐 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Live dashboard |
| GET | `/api/status` | System + per-lane summary |
| GET | `/api/signals` | Signal states & timers |
| GET | `/api/counts` | Vehicle counts per lane |
| GET | `/api/violations` | Recent violations from MongoDB |
| POST | `/api/signal/override/{lane_id}` | Manual signal override |
| WS | `/ws/frames` | Real-time frame + state stream |

---

## ⚡ Performance Tips

| Tip | Expected gain |
|-----|--------------|
| `DEVICE=cuda` (NVIDIA GPU) | 5–10× faster inference |
| `FRAME_SKIP=3` | 33% fewer frames to process |
| Run on dedicated server | Eliminates desktop rendering overhead |
| Lower `DETECTION_CONFIDENCE` for dense scenes | More detections |
| Use RTSP hardware-decoded streams | Reduced CPU load |

---

## 📦 Dependencies

- **ultralytics** — YOLOv8n + ByteTrack
- **opencv-python** — video capture & image processing
- **pytesseract** — Tesseract OCR Python binding
- **tesseract-ocr** — OCR engine (system install)
- **fastapi + uvicorn** — async web server
- **motor** — async MongoDB driver
- **loguru** — structured logging
