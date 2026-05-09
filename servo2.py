# Servo Auto-Tracking with MediaPipe Pose - CALIBRATED
# Python 3.11+ (64-bit)
# pip install mediapipe opencv-python numpy pyserial

import cv2
import mediapipe as mp
import time
import serial
import serial.tools.list_ports

# ---------- Serial Setup ----------
def find_esp32_port():
    """Auto-detect ESP32 COM port."""
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if 'CH340' in port.description or 'CP210' in port.description or 'USB' in port.description:
            return port.device
    return None

# Configure your ESP32 serial port
ESP32_PORT = find_esp32_port()  # or manually set like 'COM3' / '/dev/ttyUSB0'
ESP32_BAUD = 115200

if ESP32_PORT is None:
    print("Warning: Could not auto-detect ESP32. Please set ESP32_PORT manually.")
    ESP32_PORT = 'COM3'  # Change this to your port (Windows: COM#, Linux/Mac: /dev/ttyUSB0 or /dev/tty.SLAB_USBtoUART)

try:
    ser = serial.Serial(ESP32_PORT, ESP32_BAUD, timeout=0.1)
    time.sleep(2)  # Wait for ESP32 to reset
    print(f"Connected to ESP32 on {ESP32_PORT}")
except Exception as e:
    print(f"Error connecting to ESP32: {e}")
    print("Running in simulation mode (no servo control)")
    ser = None

# ---------- CALIBRATED Servo Control Parameters ----------
# Angle limits (match firmware AFTER trim): 60–140°
SERVO_MIN_PAN = 60.0
SERVO_MAX_PAN = 140.0
SERVO_MIN_TILT = 60.0
SERVO_MAX_TILT = 140.0
SERVO_CENTER = 90.0

# Step size (match firmware)
STEP_DEG = 5.0

# Frame dead zone (center zone where servos don't move)
DEAD_ZONE_X = 0.12  # normalized fraction of half-width (±0.12)
DEAD_ZONE_Y = 0.12  # normalized fraction of half-height (±0.12)

# Servo update rate limiting
SERVO_UPDATE_INTERVAL = 0.08   # seconds (≈12.5 Hz max) for step mode
CONTINUOUS_UPDATE_INTERVAL = 0.05  # ≈20 Hz in continuous hold
last_servo_update = 0

# Current servo positions (estimated, to keep HUD honest)
current_pan = SERVO_CENTER
current_tilt = SERVO_CENTER
servo_active = False

# Laser control (adjust commands to match your ESP32 firmware)
LASER_ON_COMMAND = b'L'
LASER_OFF_COMMAND = b'l'
laser_requested = False   # SAFER DEFAULT: start OFF
laser_on = False

# Tracking mode
continuous_mode = False  # False = step mode (press/release), True = continuous "hold"

# ---------- Crosshair drawing ----------
def draw_crosshair(img, center, size=30, gap=10, color=(0, 255, 0), thickness=2):
    """Draw a reticle centered at (x, y)."""
    x, y = int(center[0]), int(center[1])
    cv2.line(img, (x, y - gap - size), (x, y - gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + gap + size), (x, y + gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x - gap - size, y), (x - gap, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + gap + size, y), (x + gap, y), color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x, y), max(1, thickness), color, -1, cv2.LINE_AA)

def draw_target_box(img, center, size=80, color=(0, 255, 255), thickness=2):
    """Draw a box around target."""
    x, y = int(center[0]), int(center[1])
    half = size // 2
    cv2.rectangle(img, (x - half, y - half), (x + half, y + half), color, thickness, cv2.LINE_AA)

def draw_dead_zone(img, w, h):
    """Draw dead zone rectangle."""
    dead_x = int(w * DEAD_ZONE_X)
    dead_y = int(h * DEAD_ZONE_Y)
    center_x, center_y = w // 2, h // 2

    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (center_x - dead_x, center_y - dead_y),
        (center_x + dead_x, center_y + dead_y),
        (100, 100, 100), -1
    )
    cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
    cv2.rectangle(
        img,
        (center_x - dead_x, center_y - dead_y),
        (center_x + dead_x, center_y + dead_y),
        (128, 128, 128), 2, cv2.LINE_AA
    )

def calculate_servo_command(target_x, target_y, frame_w, frame_h, mirror_enabled=False):
    """
    Calculate servo movement based on target position.

    Returns: (pan_command, tilt_command) or (None, None) if in dead zone.
    """
    global current_pan, current_tilt, invert_pan, invert_tilt

    center_x = frame_w / 2.0
    center_y = frame_h / 2.0

    # Normalized error (-1..1)
    error_x = (target_x - center_x) / (frame_w / 2.0)
    if mirror_enabled:
        error_x = -error_x
    if invert_pan:
        error_x = -error_x

    error_y = (target_y - center_y) / (frame_h / 2.0)
    if invert_tilt:
        error_y = -error_y

    # Dead zone check (compare against normalized thresholds)
    if abs(error_x) < DEAD_ZONE_X and abs(error_y) < DEAD_ZONE_Y:
        return None, None

    pan_cmd = None
    tilt_cmd = None

    # Pan control (horizontal)
    if error_x > DEAD_ZONE_X:      # Target is right, move right
        pan_cmd = 'd'
        current_pan = min(SERVO_MAX_PAN, current_pan + STEP_DEG)
    elif error_x < -DEAD_ZONE_X:   # Target is left, move left
        pan_cmd = 'a'
        current_pan = max(SERVO_MIN_PAN, current_pan - STEP_DEG)

    # Tilt control (vertical)
    if error_y > DEAD_ZONE_Y:      # Target is below center, move down
        tilt_cmd = 's'
        current_tilt = max(SERVO_MIN_TILT, current_tilt - STEP_DEG)
    elif error_y < -DEAD_ZONE_Y:   # Target is above center, move up
        tilt_cmd = 'w'
        current_tilt = min(SERVO_MAX_TILT, current_tilt + STEP_DEG)

    return pan_cmd, tilt_cmd

def send_servo_command(pan_cmd, tilt_cmd):
    """Send commands to ESP32 via serial. Returns True if anything was sent."""
    global servo_active

    if ser is None:
        return False

    command_sent = False
    try:
        if pan_cmd:
            ser.write(pan_cmd.encode())
            command_sent = True
        if tilt_cmd:
            ser.write(tilt_cmd.encode())
            command_sent = True
    except Exception as e:
        print(f"Serial error: {e}")
        return False

    if command_sent:
        servo_active = True
    return command_sent

def stop_servos(quiet=False):
    """Send stop command to both servos (step mode: informational)."""
    global servo_active
    if ser:
        ser.write(b' ')  # Space acts as a "stop" signal; firmware logs it
        if not quiet:
            print("Servos stop signal sent")
    servo_active = False

def center_servos():
    """Send center command to servos."""
    global current_pan, current_tilt, servo_active
    if ser:
        ser.write(b'c')
        current_pan = SERVO_CENTER
        current_tilt = SERVO_CENTER
        print("Servos centered")
    else:
        current_pan = SERVO_CENTER
        current_tilt = SERVO_CENTER
    servo_active = False

def set_laser(state, quiet=False):
    """Toggle the laser module on the ESP32."""
    global laser_on
    if state == laser_on:
        return True
    if ser is None:
        laser_on = state
        return True
    cmd = LASER_ON_COMMAND if state else LASER_OFF_COMMAND
    try:
        ser.write(cmd)
        laser_on = state
        if not quiet:
            print(f"Laser {'ON' if state else 'OFF'}")
        return True
    except Exception as e:
        print(f"Laser control error: {e}")
        return False

# ---------- Helpers ----------
def landmark_visible(lm, idx, thresh=0.5):
    v = lm[idx].visibility
    return (0.0 <= v <= 1.0) and (v >= thresh)

def head_center_from_pose(lm, w, h, pose_enum):
    """Prefer eye center; fallback to nose. Returns (x, y) or None."""
    NOSE = pose_enum.NOSE.value
    L_EYE = pose_enum.LEFT_EYE.value
    R_EYE = pose_enum.RIGHT_EYE.value

    if landmark_visible(lm, L_EYE) and landmark_visible(lm, R_EYE):
        x = (lm[L_EYE].x + lm[R_EYE].x) * 0.5 * w
        y = (lm[L_EYE].y + lm[R_EYE].y) * 0.5 * h
        return (x, y)
    if landmark_visible(lm, NOSE, 0.3):
        return (lm[NOSE].x * w, lm[NOSE].y * h)
    return None

# ---------- Setup ----------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

# Feature toggles
show_skeleton = True
show_crosshair = True
show_target_box = True
show_dead_zone = True
auto_tracking = True  # Enable/disable servo tracking
mirror = True
rotate_180 = True

# IMPORTANT: Keep inversion only in firmware to avoid double flips
invert_pan = False    # Leave False; firmware INVERT_A handles polarity
invert_tilt = False   # Leave False; firmware INVERT_B handles polarity

# Crosshair params
crosshair_size = None
crosshair_gap = None

# Smoothing
have_last = False
last_x, last_y = 0.0, 0.0
alpha = 0.75

# Timing
prev_t = time.time()
fps = 0.0

print("=" * 60)
print("CALIBRATED SERVO AUTO-TRACKING WITH POSE DETECTION")
print("=" * 60)
print("Calibration:")
print("  Pan/Tilt range: 60° to 140° (after trim; matches firmware)")
print("  Step size: 5° (matches firmware)")
print("=" * 60)
print("Controls:")
print("  q - Quit")
print("  k - Toggle skeleton")
print("  m - Toggle mirror")
print("  z - Toggle dead zone display")
print("  o - Toggle 180 deg rotation")
print("  SPACE - Stop servos (informational)")
print("  c - Center servos (90°, 90°)")
print("  t - Toggle auto-tracking ON/OFF")
print("  x - Toggle continuous/step mode")
print("  [ ] - Crosshair size")
print("  ; ' - Crosshair gap")
print("  p - Toggle pan inversion (PC-side; prefer firmware-only)")
print("  l - Toggle tilt inversion (PC-side; prefer firmware-only)")
print("  u - Toggle laser module")
print("=" * 60)
print(f"Pan inversion: {'ON' if invert_pan else 'OFF'} | Tilt inversion: {'ON' if invert_tilt else 'OFF'}")
print(f"Laser requested default: {'ON' if laser_requested else 'OFF'}")

try:
    while True:
        if laser_requested and not laser_on:
            set_laser(True)

        ret, frame = cap.read()
        if not ret:
            break

        if rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        if mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if crosshair_size is None:
            crosshair_size = max(16, int(0.04 * min(w, h)))
            crosshair_gap  = max(6,  crosshair_size // 3)

        # MediaPipe processing
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True

        center = None
        target_locked = False

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            c = head_center_from_pose(lm, w, h, mp_pose.PoseLandmark)
            if c is not None:
                x, y = c
                if have_last:
                    x = alpha * last_x + (1 - alpha) * x
                    y = alpha * last_y + (1 - alpha) * y
                last_x, last_y = x, y
                have_last = True
                center = (x, y)
                target_locked = True

                # Auto-tracking: Send servo commands
                if auto_tracking:
                    current_time = time.time()
                    interval = CONTINUOUS_UPDATE_INTERVAL if continuous_mode else SERVO_UPDATE_INTERVAL
                    if current_time - last_servo_update >= interval:
                        pan_cmd, tilt_cmd = calculate_servo_command(x, y, w, h, mirror)
                        if pan_cmd or tilt_cmd:
                            if send_servo_command(pan_cmd, tilt_cmd):
                                last_servo_update = current_time
                        elif continuous_mode and servo_active:
                            stop_servos(quiet=True)
                            last_servo_update = current_time
            if show_skeleton:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2)
                )
        else:
            if have_last:
                center = (last_x, last_y)
            if auto_tracking and continuous_mode and servo_active:
                stop_servos(quiet=True)

        # Draw dead zone
        if show_dead_zone:
            draw_dead_zone(frame, w, h)

        # Draw screen center crosshair
        frame_center = (w // 2, h // 2)
        cv2.drawMarker(frame, frame_center, (255, 255, 255), cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)

        # Draw tracking elements
        if center is not None:
            if show_target_box:
                color = (0, 255, 0) if target_locked else (100, 100, 100)
                draw_target_box(frame, center, size=80, color=color)
            if show_crosshair:
                color = (0, 255, 0) if target_locked else (100, 100, 100)
                draw_crosshair(frame, center, crosshair_size, crosshair_gap, color, 2)
            # Line from center to target
            cv2.line(frame, frame_center, (int(center[0]), int(center[1])), (0, 255, 255), 1, cv2.LINE_AA)

        # FPS and status
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        status_color = (0, 255, 0) if target_locked else (0, 0, 255)
        status_text = "TRACKING" if (target_locked and auto_tracking) else ("LOCKED" if target_locked else "SEARCHING")
        cv2.putText(frame, status_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

        tracking_status = "AUTO: ON" if auto_tracking else "AUTO: OFF"
        tracking_color = (0, 255, 0) if auto_tracking else (128, 128, 128)
        cv2.putText(frame, tracking_status, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, tracking_color, 2, cv2.LINE_AA)

        mode_text = "CONTINUOUS" if continuous_mode else "STEP"
        cv2.putText(frame, f"Mode: {mode_text}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

        # Servo positions with range indicators (match firmware limits)
        pan_pct = ((current_pan - SERVO_MIN_PAN) / (SERVO_MAX_PAN - SERVO_MIN_PAN)) * 100.0
        tilt_pct = ((current_tilt - SERVO_MIN_TILT) / (SERVO_MAX_TILT - SERVO_MIN_TILT)) * 100.0
        cv2.putText(frame, f"Pan: {current_pan:.0f}° ({pan_pct:.0f}%)", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Tilt: {current_tilt:.0f}° ({tilt_pct:.0f}%)", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Calibrated Servo Auto-Tracking", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('k'):
            show_skeleton = not show_skeleton
        elif key == ord('m'):
            mirror = not mirror
        elif key == ord('z'):
            show_dead_zone = not show_dead_zone
        elif key == ord('o'):
            rotate_180 = not rotate_180
            print(f"Rotation: {'180 deg' if rotate_180 else 'OFF'}")
        elif key == ord('t'):
            auto_tracking = not auto_tracking
            print(f"Auto-tracking: {'ON' if auto_tracking else 'OFF'}")
            if not auto_tracking and servo_active:
                stop_servos(quiet=True)
        elif key == ord('x'):
            continuous_mode = not continuous_mode
            print(f"Mode: {'CONTINUOUS' if continuous_mode else 'STEP'}")
        elif key == ord(' '):
            stop_servos()
        elif key == ord('c'):
            center_servos()
        elif key == ord(']'):
            crosshair_size = min(200, crosshair_size + 2)
        elif key == ord('['):
            crosshair_size = max(6, crosshair_size - 2)
        elif key == ord("'"):
            crosshair_gap = min(200, crosshair_gap + 1)
        elif key == ord(';'):
            crosshair_gap = max(2, crosshair_gap - 1)
        elif key == ord('p'):
            invert_pan = not invert_pan
            print(f"Pan inversion (PC): {'ON' if invert_pan else 'OFF'}")
        elif key == ord('l'):
            invert_tilt = not invert_tilt
            print(f"Tilt inversion (PC): {'ON' if invert_tilt else 'OFF'}")
        elif key == ord('u'):
            laser_requested = not laser_requested
            if not set_laser(laser_requested):
                print("Laser command not acknowledged (check ESP32 firmware).")

finally:
    if laser_on:
        set_laser(False, quiet=True)
    if ser:
        stop_servos()
        time.sleep(0.1)
        center_servos()
        ser.close()
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    print("\nTracking stopped.")
    print(f"Final positions - Pan: {current_pan:.0f}° Tilt: {current_tilt:.0f}°")
