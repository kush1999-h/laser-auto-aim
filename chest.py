# servo_tracking.py
# Servo Auto-Tracking Laser Pointer — Distance-Aware ABS Angles (A###/B###)
# Targets CHEST by default, toggle HEAD/CHEST with 'y'
# Python 3.11+
# pip install mediapipe opencv-python numpy pyserial

import cv2
import mediapipe as mp
import time
import serial
import serial.tools.list_ports
import math

# ---------- Serial Setup ----------
def find_esp32_port():
    """Auto-detect ESP32 COM port."""
    ports = list(serial.tools.list_ports.comports())
    for port in ports:
        if any(k in port.description for k in ("CH340", "CP210", "USB")):
            return port.device
    return None

ESP32_PORT = find_esp32_port()  # or set e.g. "COM5" / "/dev/ttyUSB0"
ESP32_BAUD = 115200

try:
    if ESP32_PORT is None:
        print("Warning: Could not auto-detect ESP32. Set ESP32_PORT manually.")
        ESP32_PORT = "COM3"  # <-- change if needed
    ser = serial.Serial(ESP32_PORT, ESP32_BAUD, timeout=0.1)
    time.sleep(2)  # allow ESP32 to reset
    print(f"[OK] Connected to ESP32 on {ESP32_PORT}")
except Exception as e:
    print(f"[WARN] ESP32 serial open failed: {e}")
    print("Running in SIMULATION (no servo control).")
    ser = None

# ---------- Servo & Control Parameters ----------
SERVO_MIN_PAN  = 60.0
SERVO_MAX_PAN  = 140.0
SERVO_MIN_TILT = 60.0
SERVO_MAX_TILT = 140.0
SERVO_CENTER   = 90.0

# Legacy step mode (fallback)
STEP_DEG = 5.0
SERVO_UPDATE_INTERVAL = 0.08
CONTINUOUS_UPDATE_INTERVAL = 0.05
last_servo_update = 0

# Distance-aware ABS mode
DEMO_DISTANCE_M = 2.00      # set via 'd'
HFOV_DEG  = 70.0            # set via 'h' (must be > 0)
VFOV_DEG  = 0.0             # 0 = auto from aspect ratio
BASELINE_BX_M = 0.050       # set via 'b'  (+X right)
BASELINE_BY_M = 0.000       # (+Y up)
BASELINE_BZ_M = 0.000       # (+Z forward)
ABS_UPDATE_INTERVAL = 0.05  # 20 Hz
ANGLE_ALPHA = 0.35
SEND_EPS_DEG = 0.4
last_abs_send = 0
desired_pan = SERVO_CENTER
desired_tilt = SERVO_CENTER
use_absolute = True         # ABS A/B by default

# Live state for HUD
current_pan = SERVO_CENTER
current_tilt = SERVO_CENTER
servo_active = False
laser_on = False
laser_requested = False  # safer default

# UI & drawing
DEAD_ZONE_X = 0.12
DEAD_ZONE_Y = 0.12
show_skeleton = True
show_crosshair = True
show_target_box = True
show_dead_zone = True
auto_tracking = True
mirror = True
rotate_180 = True

# Keep PC-side inversion False; do polarity in firmware
invert_pan = False
invert_tilt = False

crosshair_size = None
crosshair_gap  = None

have_last = False
last_x, last_y = 0.0, 0.0
alpha_pix = 0.75

prev_t = time.time()
fps = 0.0

# ----- Target selection (HEAD or CHEST) -----
TARGET_MODE = "CHEST"   # default away from eyes; toggle with 'y'
CHEST_BETA  = 0.25      # 0.0 shoulders .. 1.0 hips; adjust with ',' and '.'

# ---------- Serial helpers ----------
def send_key(cmd_char: str):
    if ser is None:
        return False
    try:
        ser.write(cmd_char.encode())
        return True
    except Exception as e:
        print("Serial key error:", e)
        return False

def send_absolute_angles(pan_deg, tilt_deg):
    """Send A### and B### with newline."""
    if ser is None:
        return False
    try:
        ser.write(f"A{int(round(pan_deg))}\n".encode())
        ser.write(f"B{int(round(tilt_deg))}\n".encode())
        return True
    except Exception as e:
        print("Serial abs error:", e)
        return False

def stop_servos(quiet=False):
    global servo_active
    if ser:
        send_key(' ')
        if not quiet:
            print("Stop signal sent")
    servo_active = False

def center_servos():
    global current_pan, current_tilt, servo_active, desired_pan, desired_tilt
    if ser:
        send_key('c')
    current_pan = SERVO_CENTER
    current_tilt = SERVO_CENTER
    desired_pan = SERVO_CENTER
    desired_tilt = SERVO_CENTER
    servo_active = False
    print("Servos centered")

def set_laser(state: bool, quiet=False):
    """PC side arm/disarm; firmware keys L/l control output."""
    global laser_on
    if state == laser_on:
        return True
    if ser is None:
        laser_on = state
        return True
    try:
        send_key('L' if state else 'l')
        laser_on = state
        if not quiet:
            print(f"Laser {'ON' if state else 'OFF'}")
        return True
    except Exception as e:
        print("Laser control error:", e)
        return False

# ---------- Math helpers ----------
def deg2rad(d): return d * math.pi / 180.0
def rad2deg(r): return r * 180.0 / math.pi

def pixels_to_angles_at_distance(x, y, w, h, mirror_enabled):
    """
    Back-project pixel -> 3D at depth D, subtract baseline, compute yaw/pitch -> servo angles.
    Safe against bad/zero FOV and zero-sized frames.
    """
    w = float(max(1, int(w)))
    h = float(max(1, int(h)))

    hfov = HFOV_DEG if HFOV_DEG and HFOV_DEG > 0 else 70.0
    hfov = max(1.0, min(179.0, float(hfov)))

    if VFOV_DEG and VFOV_DEG > 0:
        vfov = max(1.0, min(179.0, float(VFOV_DEG)))
    else:
        vfov = hfov * (h / w)  # derive VFOV from aspect ratio
        vfov = max(1.0, min(179.0, vfov))

    tan_h = math.tan(math.radians(hfov * 0.5))
    tan_v = math.tan(math.radians(vfov * 0.5))
    if abs(tan_h) < 1e-6: tan_h = 1e-6
    if abs(tan_v) < 1e-6: tan_v = 1e-6

    fx = (w * 0.5) / tan_h
    fy = (h * 0.5) / tan_v
    cx, cy = w * 0.5, h * 0.5

    dx, dy = (x - cx), (y - cy)
    Xc = DEMO_DISTANCE_M * (dx / fx)
    Yc = DEMO_DISTANCE_M * (-dy / fy)  # image y down -> world y up
    Zc = DEMO_DISTANCE_M

    if mirror_enabled:
        Xc = -Xc

    # single consistent baseline subtraction (camera -> laser)
    Xl = Xc - BASELINE_BX_M
    Yl = Yc - BASELINE_BY_M
    Zl = Zc - BASELINE_BZ_M

    yaw   = math.degrees(math.atan2(Xl, Zl))                      # +right
    pitch = math.degrees(math.atan2(Yl, math.hypot(Xl, Zl)))      # +up

    pan  = max(SERVO_MIN_PAN,  min(SERVO_MAX_PAN,  SERVO_CENTER + yaw))
    tilt = max(SERVO_MIN_TILT, min(SERVO_MAX_TILT, SERVO_CENTER - pitch))
    return pan, tilt

# ---------- Drawing ----------
def draw_crosshair(img, center, size=30, gap=10, color=(0, 255, 0), thickness=2):
    x, y = int(center[0]), int(center[1])
    cv2.line(img, (x, y - gap - size), (x, y - gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + gap + size), (x, y + gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x - gap - size, y), (x - gap, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + gap + size, y), (x + gap, y), color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x, y), max(1, thickness), color, -1, cv2.LINE_AA)

def draw_target_box(img, center, size=80, color=(0, 255, 255), thickness=2):
    x, y = int(center[0]), int(center[1])
    half = size // 2
    cv2.rectangle(img, (x - half, y - half), (x + half, y + half), color, thickness, cv2.LINE_AA)

def draw_dead_zone(img, w, h):
    dead_x = int(w * DEAD_ZONE_X)
    dead_y = int(h * DEAD_ZONE_Y)
    center_x, center_y = w // 2, h // 2
    overlay = img.copy()
    cv2.rectangle(overlay, (center_x - dead_x, center_y - dead_y),
                  (center_x + dead_x, center_y + dead_y), (100, 100, 100), -1)
    cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
    cv2.rectangle(img, (center_x - dead_x, center_y - dead_y),
                  (center_x + dead_x, center_y + dead_y), (128, 128, 128), 2, cv2.LINE_AA)

# ---------- Pose setup ----------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(model_complexity=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

def landmark_visible(lm, idx, thresh=0.5):
    v = lm[idx].visibility
    return (0.0 <= v <= 1.0) and (v >= thresh)

def head_center_from_pose(lm, w, h, pose_enum):
    NOSE  = pose_enum.NOSE.value
    L_EYE = pose_enum.LEFT_EYE.value
    R_EYE = pose_enum.RIGHT_EYE.value
    if landmark_visible(lm, L_EYE) and landmark_visible(lm, R_EYE):
        x = (lm[L_EYE].x + lm[R_EYE].x) * 0.5 * w
        y = (lm[L_EYE].y + lm[R_EYE].y) * 0.5 * h
        return (x, y)
    if landmark_visible(lm, NOSE, 0.3):
        return (lm[NOSE].x * w, lm[NOSE].y * h)
    return None

def shoulder_mid_from_pose(lm, w, h, pose_enum, vis=0.5):
    LSH = pose_enum.LEFT_SHOULDER.value
    RSH = pose_enum.RIGHT_SHOULDER.value
    if landmark_visible(lm, LSH, vis) and landmark_visible(lm, RSH, vis):
        x = (lm[LSH].x + lm[RSH].x) * 0.5 * w
        y = (lm[LSH].y + lm[RSH].y) * 0.5 * h
        return (x, y)
    return None

def hip_mid_from_pose(lm, w, h, pose_enum, vis=0.4):
    LHP = pose_enum.LEFT_HIP.value
    RHP = pose_enum.RIGHT_HIP.value
    if landmark_visible(lm, LHP, vis) and landmark_visible(lm, RHP, vis):
        x = (lm[LHP].x + lm[RHP].x) * 0.5 * w
        y = (lm[LHP].y + lm[RHP].y) * 0.5 * h
        return (x, y)
    return None

def chest_center_from_pose(lm, w, h, pose_enum, beta=0.25):
    """Interpolate between shoulder mid and hip mid to approximate sternum."""
    S = shoulder_mid_from_pose(lm, w, h, pose_enum, vis=0.5)
    H = hip_mid_from_pose(lm, w, h, pose_enum, vis=0.4)
    if S and H:
        x = S[0] + beta * (H[0] - S[0])
        y = S[1] + beta * (H[1] - S[1])
        return (x, y)
    if S:
        # Fallback: slightly below shoulders
        return (S[0], S[1] + 0.06 * h)
    return head_center_from_pose(lm, w, h, pose_enum)

def target_point_from_pose(lm, w, h, pose_enum, mode="CHEST"):
    if mode.upper() == "CHEST":
        return chest_center_from_pose(lm, w, h, pose_enum, beta=CHEST_BETA)
    return head_center_from_pose(lm, w, h, pose_enum)

# ---------- Camera ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

print("=" * 60)
print("Servo Auto-Tracking — ABS Angles (A###/B###) | Target: CHEST")
print("Safety: Class II (<=1 mW) laser only, supervised indoor demo.")
print("=" * 60)
print("Hotkeys:")
print("  q quit     t auto on/off     u laser arm/disarm")
print("  c center   m mirror          o rotate 180°")
print("  k skeleton z dead-zone       g toggle ABS <-> STEP")
print("  d set distance D (meters)    h set HFOV/VFOV")
print("  b set baseline bx,by,bz (m)")
print("  y target HEAD/CHEST          ',' / '.' adjust CHEST_BETA")
print("  p/l PC invert pan/tilt (avoid; set polarity in firmware)")
print("=" * 60)

try:
    while True:
        # maintain laser armed state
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

        # pose
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True

        center = None
        target_locked = False

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            c = target_point_from_pose(lm, w, h, mp_pose.PoseLandmark, TARGET_MODE)
            if c is not None:
                x, y = c
                if have_last:
                    x = alpha_pix * last_x + (1 - alpha_pix) * x
                    y = alpha_pix * last_y + (1 - alpha_pix) * y
                last_x, last_y = x, y
                have_last = True
                center = (x, y)
                target_locked = True

                # ABS (distance-aware) or STEP control
                if auto_tracking:
                    now = time.time()
                    if use_absolute:
                        if now - last_abs_send >= ABS_UPDATE_INTERVAL:
                            target_pan, target_tilt = pixels_to_angles_at_distance(x, y, w, h, mirror)
                            # smooth in angle space
                            desired_pan  = ANGLE_ALPHA * desired_pan  + (1 - ANGLE_ALPHA) * target_pan
                            desired_tilt = ANGLE_ALPHA * desired_tilt + (1 - ANGLE_ALPHA) * target_tilt
                            if (abs(desired_pan - current_pan) > SEND_EPS_DEG or
                                abs(desired_tilt - current_tilt) > SEND_EPS_DEG):
                                if send_absolute_angles(desired_pan, desired_tilt):
                                    current_pan, current_tilt = desired_pan, desired_tilt
                                    last_abs_send = now
                    else:
                        interval = CONTINUOUS_UPDATE_INTERVAL if True else SERVO_UPDATE_INTERVAL
                        if now - last_servo_update >= interval:
                            cx, cy = w/2.0, h/2.0
                            ex = (x - cx) / (w/2.0)
                            ey = (y - cy) / (h/2.0)
                            if mirror: ex = -ex
                            if invert_pan:  ex = -ex
                            if invert_tilt: ey = -ey
                            sent = False
                            if abs(ex) >= DEAD_ZONE_X:
                                send_key('d' if ex > 0 else 'a'); sent = True
                                current_pan = max(SERVO_MIN_PAN, min(SERVO_MAX_PAN,
                                                current_pan + (STEP_DEG if ex > 0 else -STEP_DEG)))
                            if abs(ey) >= DEAD_ZONE_Y:
                                send_key('s' if ey > 0 else 'w'); sent = True
                                current_tilt = max(SERVO_MIN_TILT, min(SERVO_MAX_TILT,
                                                current_tilt + (-STEP_DEG if ey > 0 else STEP_DEG)))
                            if sent:
                                last_servo_update = now

            if show_skeleton:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2)
                )
        else:
            if have_last:
                center = (last_x, last_y)

        # overlays
        if show_dead_zone:
            draw_dead_zone(frame, w, h)

        frame_center = (w // 2, h // 2)
        cv2.drawMarker(frame, frame_center, (255, 255, 255), cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)

        if center is not None:
            color = (0, 255, 0) if target_locked else (100, 100, 100)
            if show_target_box:
                draw_target_box(frame, center, size=80, color=color)
            if show_crosshair:
                draw_crosshair(frame, center, crosshair_size, crosshair_gap, color, 2)
            cv2.line(frame, frame_center, (int(center[0]), int(center[1])), (0, 255, 255), 1, cv2.LINE_AA)

        # FPS & HUD
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        status_color = (0, 255, 0) if target_locked else (0, 0, 255)
        status_text = "TRACKING" if (target_locked and auto_tracking) else ("LOCKED" if target_locked else "SEARCHING")
        cv2.putText(frame, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

        cv2.putText(frame, f"Auto: {'ON' if auto_tracking else 'OFF'}  Mode: {'ABS' if use_absolute else 'STEP'}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if auto_tracking else (128, 128, 128), 2, cv2.LINE_AA)

        pan_pct = ((current_pan - SERVO_MIN_PAN) / (SERVO_MAX_PAN - SERVO_MIN_PAN)) * 100.0
        tilt_pct = ((current_tilt - SERVO_MIN_TILT) / (SERVO_MAX_TILT - SERVO_MIN_TILT)) * 100.0
        cv2.putText(frame, f"Pan: {current_pan:.0f}° ({pan_pct:.0f}%)  Tilt: {current_tilt:.0f}° ({tilt_pct:.0f}%)",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"D={DEMO_DISTANCE_M:.2f}m  HFOV={HFOV_DEG:.1f}  "
                            f"bx={BASELINE_BX_M:.3f} by={BASELINE_BY_M:.3f} bz={BASELINE_BZ_M:.3f}",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"VFOV={'auto' if VFOV_DEG==0 else f'{VFOV_DEG:.1f}'}  "
                            f"Target:{TARGET_MODE}  beta={CHEST_BETA:.2f}",
                    (10, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2, cv2.LINE_AA)

        cv2.imshow("Servo Tracking (ABS, CHEST)", frame)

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
            print(f"Rotation: {'180°' if rotate_180 else 'OFF'}")
        elif key == ord('t'):
            auto_tracking = not auto_tracking
            print(f"Auto-tracking: {'ON' if auto_tracking else 'OFF'}")
            if not auto_tracking and servo_active:
                stop_servos(quiet=True)
        elif key == ord(' '):
            stop_servos()
        elif key == ord('c'):
            center_servos()
        elif key == ord('p'):
            invert_pan = not invert_pan
            print(f"Pan inversion (PC): {'ON' if invert_pan else 'OFF'}  (prefer firmware)")
        elif key == ord('l'):
            invert_tilt = not invert_tilt
            print(f"Tilt inversion (PC): {'ON' if invert_tilt else 'OFF'} (prefer firmware)")
        elif key == ord('u'):
            laser_requested = not laser_requested
            if not set_laser(laser_requested):
                print("Laser command not acknowledged.")
        elif key == ord('g'):
            use_absolute = not use_absolute
            print(f"Control mode: {'ABS (A/B angles)' if use_absolute else 'STEP'}")
        elif key == ord('d'):
            try:
                val = float(input("\nEnter demo distance meters (e.g., 2.0): ").strip())
                DEMO_DISTANCE_M = val
                print(f"[SET] D = {DEMO_DISTANCE_M:.2f} m")
            except Exception as e:
                print("Bad input:", e)
        elif key == ord('b'):
            try:
                parts = input("\nEnter baseline bx,by,bz meters (e.g., 0.054,0.012,0.030): ").strip().split(',')
                BASELINE_BX_M, BASELINE_BY_M, BASELINE_BZ_M = map(float, parts[:3])
                print(f"[SET] baseline bx={BASELINE_BX_M:.3f} by={BASELINE_BY_M:.3f} bz={BASELINE_BZ_M:.3f}")
            except Exception as e:
                print("Bad input:", e)
        elif key == ord('h'):
            try:
                hf = float(input("\nEnter HFOV degrees (e.g., 70): ").strip())
                vf = float(input("Enter VFOV degrees (0 for auto by aspect): ").strip())
                if hf <= 0:
                    print("[WARN] HFOV must be > 0. Using 70.0.")
                    hf = 70.0
                HFOV_DEG = hf; VFOV_DEG = vf
                print(f"[SET] HFOV={HFOV_DEG:.1f}  VFOV={'auto' if VFOV_DEG==0 else f'{VFOV_DEG:.1f}'}")
            except Exception as e:
                print("Bad input:", e)
        elif key == ord('y'):
            TARGET_MODE = "HEAD" if TARGET_MODE == "CHEST" else "CHEST"
            print(f"Target: {TARGET_MODE}")
        elif key == ord(','):
            CHEST_BETA = max(0.00, CHEST_BETA - 0.05)
            print(f"CHEST_BETA = {CHEST_BETA:.2f}")
        elif key == ord('.'):
            CHEST_BETA = min(1.00, CHEST_BETA + 0.05)
            print(f"CHEST_BETA = {CHEST_BETA:.2f}")

finally:
    try:
        if laser_on:
            set_laser(False, quiet=True)
        if ser:
            stop_servos()
            time.sleep(0.1)
            center_servos()
            ser.close()
    except Exception:
        pass
    cap.release()
    cv2.destroyAllWindows()
    try:
        pose.close()
    except Exception:
        pass
    print("\nTracking stopped.")
    print(f"Final positions - Pan: {current_pan:.0f}°  Tilt: {current_tilt:.0f}°")
