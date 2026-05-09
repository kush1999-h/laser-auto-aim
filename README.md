# Laser Auto-Aim

An AI-powered automated laser targeting system that uses computer vision to track people and control pan/tilt servos with a laser pointer. Built with **MediaPipe**, **YOLOv8**, and **ESP32** for real-time pose detection and servo control.

**Use Case:** Educational demonstration, game mechanics, or autonomous targeting research with safe laser-only output (no projectiles).

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| **AI Pose Detection** | Real-time human pose tracking (MediaPipe + YOLOv8) |
| **Laser Targeting** | Servo-controlled pan/tilt rig with laser pointer |
| **Multi-Target Modes** | Head, chest, or hip targeting with adjustable precision |
| **Live UI Dashboard** | Real-time video feed with interactive controls |
| **Laser Arm/Disarm** | Safety-first toggle to prevent accidental firing |
| **Audio Cues** | Fire sound effects (single/burst modes) |
| **Calibration Panel** | Fine-tune targeting offset, distance, FOV, dead zones |
| **Simulation Mode** | Works without hardware for testing |
| **Serial Auto-Detection** | Automatically finds ESP32 board |

---

## 🚀 Quick Start (5 minutes)

### 1. Prerequisites
- Python 3.10+
- Webcam
- ESP32 board (optional; runs in simulation mode without it)
- Git

### 2. Clone & Setup
```bash
git clone https://github.com/yourusername/laser-auto-aim.git
cd laser-auto-aim

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Or (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run
```bash
python Finall.py
```

The app will:
- Auto-detect your ESP32 (or run in simulation)
- Open the UI with live video feed
- Display tracking overlay and controls on the right

---

## 🛠️ Hardware Setup Guide

### What You'll Need

#### Electronics
| Component | Purpose | Notes |
|-----------|---------|-------|
| **ESP32** | Microcontroller | Handles servo PWM signals |
| **2x Servo Motors** | Pan/Tilt | Standard SG90 or similar |
| **Laser Module** | Targeting pointer | 5mW red laser, 5V compatible |
| **USB Cable** | ESP32 connection | Data + power |
| **Webcam** | Pose detection | Any OpenCV-compatible camera |

#### Optional Audio
- `single_fire.mp3` - Single shot sound effect
- `burst_fire.mp3` - Burst fire sound effect

### Wiring Diagram
```
ESP32 (UART)
  ├─ GPIO pins → Servo 1 (Pan)
  ├─ GPIO pins → Servo 2 (Tilt)
  └─ GPIO pins → Laser Module (PWM control)

USB → Webcam (to host PC)
```

### ESP32 Firmware Requirements
Your ESP32 firmware must understand these commands:
- `A###` - Pan servo angle (0-180)
- `B###` - Tilt servo angle (0-180)
- `L` / `l` - Laser ON / OFF
- `c` - Center servos
- Space - Stop motion

### Assembly Tips
1. **Mount servos** on a stable pan/tilt bracket
2. **Attach laser** to the tilt servo arm (ensure safe, low-power)
3. **Position webcam** to see the target area
4. **Connect ESP32** via USB to your PC
5. **Test servo movement** before enabling laser

---

## 📖 Step-by-Step Installation

### Step 1: Install Python
Ensure Python 3.10 or newer:
```bash
python --version
```

### Step 2: Clone Repository
```bash
git clone https://github.com/yourusername/laser-auto-aim.git
cd laser-auto-aim
```

### Step 3: Create Virtual Environment
```bash
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Git Bash / WSL
python -m venv .venv
source .venv/Scripts/activate

# macOS/Linux
python -m venv .venv
source .venv/bin/activate
```

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

**Note:** Windows users: `playsound==1.2.2` is pinned because v1.3.0 has issues. This is already configured in `requirements.txt`.

### Step 5: Test Installation
```bash
# Just verify imports work
python -c "import cv2, mediapipe, ultralytics; print('✓ All dependencies installed')"
```

---

## 🎮 Running the Application

### Main Application (Recommended)
```bash
python Finall.py
```

This launches the **full dashboard** with:
- Live video feed (left side)
- Interactive control panel (right side)
- Real-time pose tracking overlay

### Alternative Scripts

**Single-Person Tracker (Software Only)**
```bash
python aim.py
```
Uses MediaPipe for clean single-target overlay testing.

**Multi-Person Tracker (Software Only)**
```bash
python Maim.py
```
Uses YOLOv8 for multi-person detection and tracking.

---

## 🎛️ Using the Dashboard

### Tracking Tab

| Control | Function |
|---------|----------|
| **Engage / Disengage** | Enable/disable auto-tracking. Fire is blocked when disengaged. |
| **Laser ON / OFF** | Arm/disarm the laser independently from servos. |
| **Target Mode** | Choose Head / Chest / Hip targeting point. |
| **Chest Offset** | (Chest mode only) Slide from shoulders (0.0) to hips (1.0). |
| **Fire Mode** | Select Single or Burst audio cue. |
| **Fire Button** | Activate only when target locked AND engaged. |
| **Display Toggles** | Show/hide skeleton, crosshair, target box, dead zones. |
| **Behavior Options** | Mirror preview, rotate 180°, invert pan/tilt. |
| **Control Mode** | ABS (angles) or STEP (legacy nudge). |
| **Servo Actions** | Center, stop, or reset smoothing. |

### Calibration Tab

Fine-tune everything here:
- **Demo Distance** - Expected target distance (meters)
- **FOV (H/V)** - Camera horizontal/vertical field of view
- **Baseline Offsets** - Camera-to-laser offset (X, Y, Z)
- **Crosshair Size** - Visual aiming point size
- **Dead Zone** - Ignore small servo jitter (0.0 - 1.0)
- **Live Log** - Every change is recorded for debugging

---

## ⚙️ Configuration

### Servo Calibration File
```json
{
  "pan_min": 0,
  "pan_max": 180,
  "tilt_min": 0,
  "tilt_max": 180,
  "smoothing": 0.7
}
```

Edit `servo_calibration.json` to adjust servo limits and smoothing.

### Environment Variables (Optional)
```bash
# Set serial port manually (bypasses auto-detection)
set SERVO_PORT=COM3  # Windows
export SERVO_PORT=/dev/ttyUSB0  # Linux

# Disable laser by default
set LASER_DISABLED=1
```

---

## 📊 How It Works

```
Video Frame
    ↓
[MediaPipe / YOLOv8] ← AI Pose Detection
    ↓
Person Location (X, Y)
    ↓
[Calibration Math] ← Offset & FOV adjustment
    ↓
Servo Angles (Pan, Tilt)
    ↓
[Serial Command] → ESP32
    ↓
Servos Move + Laser Points
```

---

## 🐛 Troubleshooting

### "No ESP32 Found"
✓ **Solution:** App falls back to simulation. Test UI and audio without hardware.
- Check USB cable connection
- Verify ESP32 drivers (CH340 or CP2102)
- In Windows Device Manager, look for "COM" port

### Video Feed Not Appearing
✓ **Solution:** Webcam permission or OpenCV issue.
```bash
# Test webcam
python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"
```

### Laser Won't Arm
✓ **Solution:** Check engage toggle AND laser arm toggle. Both must be ON.
- Verify `L` command is recognized by ESP32

### Audio Not Playing
✓ **Solution:** Optional feature. Add `single_fire.mp3` and `burst_fire.mp3` to project root.
- Audio files are optional; system works without them

### Targeting Inaccurate
✓ **Solution:** Calibrate! Use the Calibration tab:
1. Set Demo Distance (target range)
2. Adjust FOV if needed
3. Fine-tune baseline offsets (bx, by, bz)
4. Test head/chest/hip accuracy

### "ImportError: No module named 'mediapipe'"
✓ **Solution:** Virtual environment not activated.
```bash
# Reactivate and reinstall
source .venv/Scripts/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```

---

## 📁 File Reference

| File | Purpose |
|------|---------|
| `Finall.py` | **Main application** - Full dashboard with UI |
| `aim.py` | Single-person MediaPipe demo |
| `Maim.py` | Multi-person YOLO demo |
| `servo.py` | Servo control utilities |
| `servo2.py` | Alternative servo implementation |
| `calibration.py` | Calibration helper functions |
| `chest.py` | Chest-targeting math |
| `servo_calibration.json` | Servo config and limits |
| `requirements.txt` | Python dependencies |
| `yolov8n-pose.pt` | YOLOv8 nano model (pre-trained) |

---

## 🔒 Safety Notes

⚠️ **Laser Safety**
- Use low-power (≤5mW) laser modules only
- **Never** point at eyes, reflective surfaces, or people's faces unless in controlled testing
- Treat the laser like a real weapon during demos
- Always keep laser disarm toggle accessible
- Supervise operation at all times

---

## 📝 License & Credits

This project uses:
- **MediaPipe** (Google) - Pose detection
- **YOLOv8** (Ultralytics) - Object detection
- **OpenCV** - Computer vision
- **PySerial** - Serial communication
- **Tkinter** - UI framework

---

## 🤝 Contributing

Found a bug or have an improvement? Feel free to submit issues and pull requests!

### Tracking Tab

- **Engage / Disengage** - Arms or halts auto tracking. Fire is disabled while disengaged.
- **Laser ON/OFF** - Sends `L`/`l` to the ESP32 so you can arm the laser separately from the servos.
- **Targeting**
  - Head / Chest / Hip selection.
  - Chest offset slider (beta): 0.0 aims near the shoulders, 1.0 aims near the hips.
- **Fire Mode** - Pick Single or Burst audio cue, then press **Fire** when a target is locked.
- **Display Options** - Toggle skeleton, crosshair, target box, and dead-zone overlays.
- **Behaviour** - Mirror preview, 180 deg rotation, and PC-side pan/tilt inversion if firmware polarity cannot be changed.
- **Control Mode** - Switch between ABS (angle commands) and STEP (legacy nudge mode).
- **Servo Actions** - Center servos, stop motion (space), or reset the smoothing filter.

### Calibration Tab

- Demo distance, HFOV, and VFOV (with auto option).
- Baseline offsets (`bx`, `by`, `bz`) between camera and laser.
- Crosshair auto-sizing with manual size/gap overrides.
- Dead-zone ratio slider.
- Scrollable log panel that records every state change.

## Troubleshooting

- If no ESP32 is found the app enters simulation. You can still test the UI and audio.
- Playsound is optional; without it you will see a log warning and the Fire button stays silent.
- MediaPipe requires CPU SIMD extensions; run inside the provided virtual environment to avoid DLL conflicts on Windows.
- If the video feed appears mirrored or upside down, use the Behaviour toggles to correct it instead of editing the code.

## Other Scripts

- `aim.py` - Single-person MediaPipe tracker for software-only HUD prototyping.
- `Maim.py` - YOLOv8 multi-person tracker (requires the included `yolov8n-pose.pt` and Ultralytics).

Both scripts keep their original keyboard shortcuts and benefit from the same dependency stack.

## Repository Layout

```
Finall.py           # Servo + UI controller (primary entry point)
aim.py              # MediaPipe single-target HUD
Maim.py             # YOLOv8 multi-target HUD
servo.py            # Legacy servo helper scripts
servo_calibration.json
requirements.txt
README.md
single_fire.mp3     # optional (user-supplied)
burst_fire.mp3      # optional (user-supplied)
```

Feel free to adapt the UI or add new targeting zones-- Finall.py` keeps the logic modular so you can drop in additional interpolations or hardware actions.
