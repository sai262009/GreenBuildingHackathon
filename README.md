# 🌿 Green Campus: Green Building Digital Twin

An admin dashboard and 3D digital twin for a college academic block (8 classrooms, 2 floors), with AI-assisted reports and chat, plus a standalone YOLO-World camera detector.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask)
![Three.js](https://img.shields.io/badge/Three.js-r128-black?logo=threedotjs)
![YOLO-World](https://img.shields.io/badge/YOLO--World-v2-blue)

> [!IMPORTANT]
> **The dashboard and 3D twin run on simulated data.** No real sensors or relays are connected. The webcam detector (`detect_objects.py`) is a separate program and does not feed the dashboard.

## Contents

- [Features](#features)
- [How it fits together](#how-it-fits-together)
- [Quick start](#quick-start)
- [YOLO model downloads](#yolo-model-downloads)
- [Object detection](#object-detection)
- [Using the dashboard](#using-the-dashboard)
- [Statistics explained](#statistics-explained)
- [Controls and automation](#controls-and-automation)
- [3D twin and CCTV](#3d-twin-and-cctv)
- [API and data storage](#api-and-data-storage)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)

## Features

- Live building overview: occupancy, energy, CO₂, waste and alerts
- Remote control of lights, AC, fans, projectors, speakers and door locks (simulated)
- **AI auto-handoff**: rule-based automation that cuts idle-room waste
- Daily and monthly reports with charts and PDF export
- **Ask AI** chat (Google Gemini) over current and stored building data
- 3D twin with simulated CCTV, playback and detection overlays
- Real-time webcam or phone-camera detection of people, devices and lit lamps

## How it fits together

```mermaid
flowchart LR
    UI[Admin panel<br>index.html] -->|snapshots, chat, PDF| API[Flask<br>app.py]
    API --> DB[(SQLite<br>campus.db)]
    API --> G[Gemini API]
    UI -->|CCTV tab iframe| TWIN[3D twin<br>twin.html]
    CAM[Webcam / phone] --> DET[detect_objects.py<br>standalone]
```

```
.
├── detect_objects.py          # YOLO-World live detection
├── requirements-detect.txt    # detector dependencies
└── building/
    ├── app.py                 # Flask backend
    ├── requirements.txt       # backend dependencies
    ├── .env.example
    └── static/
        ├── index.html         # admin dashboard
        └── twin.html          # 3D twin + CCTV
```

## Quick start

### 1. Dashboard and 3D twin

Needs Python 3.10+ and an internet connection (Three.js and fonts load from CDNs).

```bash
git clone https://github.com/<your-username>/GreenBuildingHackathon.git
cd GreenBuildingHackathon/building

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # Windows: copy .env.example .env
python app.py
```

Open **http://127.0.0.1:5000**. The 3D twin is at `/twin.html`.

In VS Code, open the `building` folder and press **F5**.

### 2. Gemini key (optional)

Get a key from [Google AI Studio](https://aistudio.google.com) and edit `building/.env`:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Without a key, everything except **Ask AI** still works, and reports use a built-in rule-based analyzer.

> [!NOTE]
> Google has deprecated `gemini-2.5-flash` (the code's default) and [routes its requests to `gemini-3.5-flash-lite`](https://ai.google.dev/gemini-api/docs/changelog). `GEMINI_MODEL` applies to chat. Reports use the model picked in **⚙ Settings**, whose list still contains older models.

Never commit `.env`.

## YOLO model downloads

Ultralytics downloads the weights automatically on first run. For manual or offline setup, download a file and place it in the folder you run the script from.

| Model | Download | COCO mAP50-95 | Use |
|---|---|---|---|
| YOLOv8s-worldv2 | [yolov8s-worldv2.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt) | 37.7 | **Default**, fastest of these |
| YOLOv8m-worldv2 | [yolov8m-worldv2.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-worldv2.pt) | 43.0 | Balanced |
| YOLOv8l-worldv2 | [yolov8l-worldv2.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8l-worldv2.pt) | 45.8 | More accurate, GPU advised |
| YOLOv8x-worldv2 | [yolov8x-worldv2.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8x-worldv2.pt) | 47.1 | Most accurate, slowest |

Scores are published benchmarks from the [Ultralytics YOLO-World docs](https://docs.ultralytics.com/models/yolo-world/), not measurements of this project.

The first run also fetches a CLIP text encoder for the class prompts, so it needs internet. Ultralytics may install its CLIP package from GitHub, which requires [Git](https://git-scm.com/downloads).

## Object detection

From the repository root, in a virtual environment:

```bash
pip install -r requirements-detect.txt
python detect_objects.py
```

It uses an NVIDIA GPU (CUDA) or Apple GPU (MPS) when PyTorch can see one, otherwise the CPU. For CUDA, install the matching build from [pytorch.org](https://pytorch.org/get-started/locally/).

### Video sources

```bash
python detect_objects.py --list-cameras                      # find camera numbers
python detect_objects.py --source 0                          # webcam (default)
python detect_objects.py --source http://PHONE_IP:4747/video # phone stream
python detect_objects.py --source droidcam                   # DroidCam window (Windows)
python detect_objects.py --source "window:Iriun"             # window by title (Windows)
python detect_objects.py --source screen                     # drag a box on screen
python detect_objects.py --source classroom.mp4              # video file
python detect_objects.py --model yolov8l-worldv2.pt          # larger model
```

### Options

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Camera number, URL, file, `droidcam`, `window:<title>` or `screen` |
| `--model` | `yolov8s-worldv2.pt` | Weights file |
| `--custom` | off | Treat `--model` as your own trained YOLO model |
| `--imgsz` | `416` | Model input size; lower is faster |
| `--det-width` | `640` | Frame width used for detection; higher finds smaller objects |
| `--width` | `1920` | Maximum display width |
| `--cam-size` | highest | Force a resolution, e.g. `1280x720` |
| `--ai-fps` | `4` | Maximum detections per second |
| `--flip` | `1` | Mirror horizontally; use `0` to disable |
| `--crop` | `0,0,0,0` | Trim captured window: left, top, right, bottom |
| `--fullscreen` | off | Start full screen |

### Keys

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `f` | Toggle full screen |
| `m` | Toggle mirroring |
| `+` / `=` | **Stricter**: raise thresholds (fewer detections) |
| `-` | **Looser**: lower thresholds (more detections) |

### What it detects

| Class | Base confidence |
|---|---|
| Person | 0.35 |
| Laptop | 0.30 |
| Mobile phone | 0.25 |
| Light, Fan, AC | 0.20 |
| Light (on) | Image-processing check, not a model class |

**Light (on)** marks a small, compact, saturated-white spot that is away from people and screens, is in the upper frame or inside a detected light, is not surrounded by glare, and stays put for several frames. Bright windows or unusual camera exposure can still cause errors.

The overlay shows video FPS, AI FPS, sensitivity multiplier, mirror state and per-class counts. Counts are live only and are not saved.

## Using the dashboard

| Tab | What you do there |
|---|---|
| **Overview** | Watch KPIs, the building map, timetable and room table; run **Analyze now** |
| **CCTV** | View the simulated cameras |
| **Control** | Switch devices, set temperature, lock doors |
| **Alerts** | Work through incidents by priority; **Fix now** |
| **Reports** | Generate reports and suggestions, export PDF |
| **Ask AI** | Ask about energy, alerts, rooms and history |

The header has the simulated clock, the **AI handoff** switch, **⚙ Settings** and a link to the 3D twin.

### Settings

| Setting | Effect |
|---|---|
| Simulation speed | 1×, 5× (default) or 15× simulated minutes per 0.6 s |
| Consumption mode | Random, Low or High occupancy and usage |
| Gemini API key | Browser-side fallback for reports; saved in `localStorage`. Prefer `.env` |
| Model | Gemini model for reports |
| Export stored data | Download stored data as JSON |

**Demo triggers:** next morning (08:50), heatwave on/off, litter rush, intruder (25 simulated minutes) and devices left on.

### Timetable

| Slot | Time |
|---|---|
| Period 1 | 09:00–09:45 |
| Period 2 | 09:45–10:30 |
| Period 3 | 10:45–11:30 |
| Period 4 | 11:30–12:15 |
| Lab | 13:15–16:00 |

## Statistics explained

### Overview cards

| Statistic | Meaning |
|---|---|
| People in building | Current occupancy out of 320 seats, with live load in kW |
| Energy today | kWh since simulated midnight, with CO₂ at **0.82 kg/kWh** |
| Wasted right now | Power drawn by empty rooms (kW), and wasted energy today (kWh) |
| Open alerts | Unresolved alerts and how many are critical |

### Power model

| Device | Load per room |
|---|---|
| Lights | 0.072 kW (×0.6 with the dimming policy and under 16 people) |
| AC | 1.5 kW at 23 °C, about 6% less per degree higher |
| Fan L1 / L2 / L3 | 0.020 / 0.045 / 0.075 kW |
| Projector | 0.25 kW |
| Speaker | 0.025 kW |

### Tables and views

- **Resource consumption:** today's kWh and share by device type.
- **Consumption by room:** kWh, wasted kWh, person-hours and **kWh per person-hour** (lower is better).
- **Room table:** status, people, temperature, power, devices, bin level and door.
- **Building map:** switch between occupancy, energy, temperature and waste. Grey is none, green low, orange medium, red high.
- **AI card:** number of automated actions, cleanings, active policies and recent log.

### Reports

Choose **Today**, **Last 7 days** or **Last 30 days**, then **Generate detailed report** or **Generate AI suggestions**. Reports can be generated automatically every 6 simulated hours or daily at 18:00.

| Report | KPIs | Charts |
|---|---|---|
| Daily | Energy, CO₂, waste %, open alerts, AI actions, mode | Hourly energy vs. people, energy by type, energy per room, room × hour heatmap |
| 7 / 30 days | Period, energy, CO₂, waste %, average per day | Daily energy, daily waste %, room energy, energy by type, alerts per day |

PDFs are built by the backend (ReportLab), with a browser fallback. **Print / Save as PDF** is also available.

> [!WARNING]
> The 7 and 30-day history and the monthly room figures are **generated demo data**. The 30-day "before and after AI handoff" comparison (days 1–15 vs. 16–30) is built into that data and is not a measured saving.

### Smart suggestions

Ranked by a rule engine. **Use this suggestion** stores it as a policy for AI handoff.

| Suggestion | Estimated saving shown (per month) |
|---|---|
| 2-minute auto-off in the most wasteful room | 70% of that room's waste |
| Lunch shutdown, 12:15–13:15 | 4% of total |
| AC setpoint 24 °C | 6% of AC energy |
| Eco mode for the least-used room | 30% of that room |
| Occupancy-based lighting | 3% of total |
| Post-break cleaning round | Cleanliness only |

These are heuristic estimates.

## Controls and automation

### Manual control

| Control | Action |
|---|---|
| Light, AC, Projector, Speaker | On / off per room |
| Setpoint − / + | 18–28 °C |
| Fan | Cycles Off → L1 → L2 → L3 |
| Door | Locked / open |
| Lockdown all | Locks every door |
| Turn off idle rooms | Switches off devices in empty rooms |

A per-room change pauses AI handoff **in that room** for 30 simulated minutes.

### AI auto-handoff rules

These are fixed rules in the browser, not Gemini. Gemini writes analysis and chat replies; it cannot operate devices.

| Condition | Action |
|---|---|
| Empty, class within 10 min, above 25 °C | Pre-cool |
| Empty 5 min, no class within 10 min | All devices off |
| Occupied | Fan L1 (1–15 people), L2 (16–30), L3 (over 30) |
| Bin over 80% or more than 6 litter items | Send cleaner (12 min) |
| 17:00 onwards or before 07:30 | Lock doors |
| Intruder detected | Lock door, log security paging and CCTV tag |

Active suggestions change these rules: a shorter shut-off delay, lunch shutdown, 24 °C minimum setpoint, eco AC, dimming or an extra cleaning round.

### Alerts

| Alert | Raised when | Priority |
|---|---|---|
| Intruder | Unauthorized presence | P1 |
| Idle devices | Empty 5+ min with devices on | P2; P1 after 40 min |
| Bin | Over 80% | P2; P1 at 100% |
| Hot room | Over 30 °C while occupied | P2 |
| Unlocked door | After hours | P2 |
| Litter | More than 6 items | P3 |

## 3D twin and CCTV

The twin runs **its own simulation**. Changes in the dashboard's Control tab do not appear in it, and the reverse.

| Action | Input |
|---|---|
| Orbit / move / zoom | Drag / right-drag or arrow keys / scroll |
| Select a room | Click it |
| Views | Both floors, ground, first, roof, X-ray walls, labels, night, auto-rotate |
| Camera | Overview, top view, hallway, inside room, zoom |
| Building-wide | Lights, fans, AC, hallway lights, room modes, litter rate, break rush, cleaning |
| Room panels | Manual / High / Low / Random, devices, door, fill or empty seats, open camera |

**CCTV:** pick a camera, rewind 10 s, pause, play at 1× / 2× / 4×, return to live, zoom up to 10×, drag to look around, double-click to reset, enlarge and toggle **Detection**. The overlay is computed from the 3D scene, not by YOLO.

## API and data storage

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Status, key present, stored record counts |
| POST | `/api/gemini` | One-off Gemini prompt |
| POST | `/api/snapshot` | Store state, events and parameter changes |
| GET | `/api/export` | Export data (first 5,000 snapshots, all events, changes and chats) |
| GET | `/api/chats` | List chats |
| GET / DELETE | `/api/chats/<id>` | Read or delete a chat |
| POST | `/api/chat` | Send a chat message |
| POST | `/api/pdf` | Build a report PDF |

Data is stored in `building/campus.db` (tables `snapshots`, `events`, `param_log`, `chats`, `messages`). Stop the server and delete the file to reset.

**Privacy:** reports send building data to Google Gemini. Ask AI also sends the conversation, stored history and excerpts of earlier chats.

**Security:** there is no authentication and `app.py` runs with Flask debug mode on. Keep it on `127.0.0.1`; do not deploy it publicly as is.

## Troubleshooting

| Problem | Fix |
|---|---|
| `GEMINI_API_KEY is not set in .env` | Add the key to `building/.env` and restart |
| Gemini model error | Set `GEMINI_MODEL` (chat) or change **Model** in Settings (reports) to a [currently supported model](https://ai.google.dev/gemini-api/docs/models) |
| Ask AI is disabled | Run `python app.py` and use the `127.0.0.1:5000` address, not the HTML file |
| Camera will not open | Close other camera apps, then run `--list-cameras` |
| Phone stream fails | Put phone and PC on the same network; check the IP and port |
| Detection is slow | Use the `s` model, `--imgsz 320`, `--ai-fps 2` |
| Small objects missed | Use `--det-width 960 --imgsz 640`, or a larger model |
| CLIP install error | Install Git and run again |

## Limitations

- Building data, sensors, device control and cameras in the dashboard are simulated.
- The detector is not connected to the dashboard.
- Energy-by-type ignores the AC setpoint and dimming adjustments, so it may not add up to the total.
- The phone-stream fallback reader does not verify HTTPS certificates; use it only on a trusted network.

## Acknowledgements

[Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0 or commercial licence), [YOLO-World](https://github.com/AILab-CVC/YOLO-World), [Three.js](https://threejs.org), [Flask](https://flask.palletsprojects.com), [ReportLab](https://www.reportlab.com) and [Google Gemini](https://ai.google.dev).
"# GreenBuildingHackathon" 
