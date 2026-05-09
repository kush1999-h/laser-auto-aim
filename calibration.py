# # servo2.py — Calibration: offsets, orientation, distance D, baseline → servo_calibration.json
# # pip install opencv-python mediapipe pyserial numpy

# import cv2, mediapipe as mp, time, serial, serial.tools.list_ports, json, os, math, datetime

# CAL_FILE = "servo_calibration.json"

# def find_esp32_port():
#     for p in serial.tools.list_ports.comports():
#         if any(k in p.description for k in ("CH340","CP210","USB")): return p.device
#     return None

# ESP32_PORT = find_esp32_port() or "COM3"
# ESP32_BAUD = 115200
# try:
#     ser = serial.Serial(ESP32_PORT, ESP32_BAUD, timeout=0.1)
#     time.sleep(2); print(f"[SERIAL] {ESP32_PORT}")
# except Exception as e:
#     print("[SERIAL] Not connected:", e); ser=None

# # Defaults
# pan=90.0; tilt=90.0
# PAN_OFFSET_DEG=0.0; TILT_OFFSET_DEG=0.0
# HFOV_DEG=70.0; VFOV_DEG=43.0
# DEMO_DISTANCE_M=2.0
# BASELINE_BX_M,BASELINE_BY_M,BASELINE_BZ_M = 0.05,0.00,0.00
# mirror=True; rotate_180=True; invert_pan=False; invert_tilt=True
# auto_test=False; step=1.0

# def send_abs(a,b):
#     if ser is None: return
#     ser.write(f"A{int(round(a))}\n".encode()); ser.write(f"B{int(round(b))}\n".encode())

# def set_laser(on):
#     if ser is None: return
#     ser.write(b'L' if on else b'l')

# def load_cal():
#     global PAN_OFFSET_DEG,TILT_OFFSET_DEG,mirror,rotate_180,invert_pan,invert_tilt
#     global HFOV_DEG,VFOV_DEG,DEMO_DISTANCE_M,BASELINE_BX_M,BASELINE_BY_M,BASELINE_BZ_M
#     if not os.path.exists(CAL_FILE): return
#     d=json.load(open(CAL_FILE))
#     PAN_OFFSET_DEG  = float(d.get("pan_offset_deg",PAN_OFFSET_DEG))
#     TILT_OFFSET_DEG = float(d.get("tilt_offset_deg",TILT_OFFSET_DEG))
#     mirror          = bool(d.get("mirror",mirror))
#     rotate_180      = bool(d.get("rotate_180",rotate_180))
#     invert_pan      = bool(d.get("invert_pan",invert_pan))
#     invert_tilt     = bool(d.get("invert_tilt",invert_tilt))
#     HFOV_DEG        = float(d.get("hfov_deg",HFOV_DEG))
#     VFOV_DEG        = float(d.get("vfov_deg",VFOV_DEG))
#     DEMO_DISTANCE_M = float(d.get("demo_distance_m",DEMO_DISTANCE_M))
#     base = d.get("baseline",{})
#     BASELINE_BX_M   = float(base.get("bx_m",BASELINE_BX_M))
#     BASELINE_BY_M   = float(base.get("by_m",BASELINE_BY_M))
#     BASELINE_BZ_M   = float(base.get("bz_m",BASELINE_BZ_M))
#     print(f"[CAL] Loaded {CAL_FILE}")

# def save_cal():
#     d=dict(
#         pan_offset_deg=PAN_OFFSET_DEG, tilt_offset_deg=TILT_OFFSET_DEG,
#         mirror=mirror, rotate_180=rotate_180, invert_pan=invert_pan, invert_tilt=invert_tilt,
#         hfov_deg=HFOV_DEG, vfov_deg=VFOV_DEG, demo_distance_m=DEMO_DISTANCE_M,
#         baseline=dict(bx_m=BASELINE_BX_M, by_m=BASELINE_BY_M, bz_m=BASELINE_BZ_M),
#         created_at=datetime.datetime.utcnow().isoformat()+"Z"
#     )
#     json.dump(d, open(CAL_FILE,"w"), indent=2)
#     print(f"[CAL] Saved → {CAL_FILE}")

# load_cal()

# mp_pose=mp.solutions.pose; pose=mp_pose.Pose(model_complexity=1,min_detection_confidence=0.7,min_tracking_confidence=0.7)
# cap=cv2.VideoCapture(0, cv2.CAP_DSHOW)
# if not cap.isOpened(): cap=cv2.VideoCapture(0)
# if not cap.isOpened(): raise RuntimeError("Webcam not found")
# send_abs(pan,tilt); set_laser(False)

# def deg2rad(d): return d*math.pi/180.0
# def rad2deg(r): return r*180.0/math.pi

# def pix2ang_dist(x,y,w,h, mirror_enabled, D_m, bx,by,bz, hfov,vfov):
#     fx=(w*0.5)/math.tan(deg2rad(hfov*0.5)); fy=(h*0.5)/math.tan(deg2rad(vfov*0.5))
#     cx,cy=w*0.5,h*0.5; dx,dy=(x-cx),(y-cy)
#     Xc=D_m*(dx/fx); Yc=D_m*(-dy/fy); Zc=D_m
#     if mirror_enabled: Xc=-Xc
#     Xl=Xc-bx; Yl=Yc-by; Zl=Zc-bz
#     yaw=rad2deg(math.atan2(Xl,Zl)); pitch=rad2deg(math.atan2(Yl,math.hypot(Xl,Zl)))
#     pan  = 90 + yaw + PAN_OFFSET_DEG
#     tilt = 90 + (-pitch) + TILT_OFFSET_DEG
#     return max(60,min(140,pan)), max(60,min(140,tilt))

# print("="*60)
# print("servo2.py — Calibration")
# print("m mirror  o rotate  i invert-pan  a/d/w/s nudge ±1°  [ ] step-size")
# print("ENTER capture offsets  p save JSON  t auto-test on/off")
# print("d set distance  b set baseline  h set HFOV/VFOV  c center  u laser  q quit")
# print("="*60)

# cross=None; test_prev=time.time(); ANGLE_ALPHA=0.35
# try:
#     while True:
#         ok,frame=cap.read()
#         if not ok: break
#         if rotate_180: frame=cv2.rotate(frame, cv2.ROTATE_180)
#         if mirror: frame=cv2.flip(frame,1)
#         h,w=frame.shape[:2]
#         vfov = VFOV_DEG if VFOV_DEG>0 else HFOV_DEG*(h/max(1.0,float(w)))
#         rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); rgb.flags.writeable=False
#         res=pose.process(rgb); rgb.flags.writeable=True

#         if res.pose_landmarks:
#             P=mp_pose.PoseLandmark; lm=res.pose_landmarks.landmark
#             L,R,N=P.LEFT_EYE.value,P.RIGHT_EYE.value,P.NOSE.value
#             if (0.5<=lm[L].visibility<=1 and 0.5<=lm[R].visibility<=1):
#                 cross=((lm[L].x+lm[R].x)*0.5*w, (lm[L].y+lm[R].y)*0.5*h)
#             elif (0.3<=lm[N].visibility<=1):
#                 cross=(lm[N].x*w, lm[N].y*h)

#         # auto test: aim at head using current offsets/D/baseline (for validation)
#         if auto_test and cross and (time.time()-test_prev)>=0.05:
#             tp,tt = pix2ang_dist(cross[0],cross[1],w,h, mirror, DEMO_DISTANCE_M,
#                                  BASELINE_BX_M,BASELINE_BY_M,BASELINE_BZ_M, HFOV_DEG, vfov)
#             pan = ANGLE_ALPHA*pan + (1-ANGLE_ALPHA)*tp
#             tilt= ANGLE_ALPHA*tilt+ (1-ANGLE_ALPHA)*tt
#             send_abs(pan,tilt); test_prev=time.time()

#         # overlays
#         cx,cy=w//2,h//2
#         cv2.drawMarker(frame,(cx,cy),(255,255,255),cv2.MARKER_CROSS,20,2)
#         if cross: cv2.circle(frame,(int(cross[0]),int(cross[1])),6,(0,255,0),2)
#         y0=24; dy=26
#         def put(s,y,c=(255,255,255)): cv2.putText(frame,s,(10,y),cv2.FONT_HERSHEY_SIMPLEX,0.6,c,2)
#         put(f"Pan {pan:.1f} Tilt {tilt:.1f}  step {step:.1f}°", y0)
#         put(f"mirror={mirror} rot180={rotate_180} inv_pan={invert_pan}", y0+dy,(200,200,200))
#         put(f"D={DEMO_DISTANCE_M:.2f}m  bx={BASELINE_BX_M:.3f} by={BASELINE_BY_M:.3f} bz={BASELINE_BZ_M:.3f}", y0+2*dy,(0,255,255))
#         put(f"HFOV={HFOV_DEG:.1f} VFOV={vfov:.1f}  offsets pan={PAN_OFFSET_DEG:.1f} tilt={TILT_OFFSET_DEG:.1f}", y0+3*dy,(0,200,255))
#         put(f"auto-test={'ON' if auto_test else 'OFF'}", y0+4*dy,(0,255,0) if auto_test else (160,160,160))

#         cv2.imshow("servo2.py — calibration", frame)
#         k=cv2.waitKey(1)&0xFF
#         if k==ord('q'): break
#         elif k==ord('m'): mirror=not mirror
#         elif k==ord('o'): rotate_180=not rotate_180
#         elif k==ord('i'): invert_pan=not invert_pan
#         elif k==ord('c'): pan=90; tilt=90; send_abs(pan,tilt)
#         elif k==ord('u'): set_laser(True) if ser else None
#         elif k==ord('t'): auto_test=not auto_test
#         elif k==ord('['): step=max(0.5, step-0.5)
#         elif k==ord(']'): step=min(10.0, step+0.5)
#         elif k in (ord('a'),ord('d'),ord('w'),ord('s')):
#             if   k==ord('a'): pan=max(60,pan-step)
#             elif k==ord('d'): pan=min(140,pan+step)
#             elif k==ord('w'): tilt=min(140,tilt+step)      # up
#             elif k==ord('s'): tilt=max(60, tilt-step)      # down
#             send_abs(pan,tilt)
#         elif k==13:  # ENTER capture offsets
#             PAN_OFFSET_DEG  = pan - 90.0
#             TILT_OFFSET_DEG = tilt - 90.0
#             print(f"[CAPTURE] offsets pan={PAN_OFFSET_DEG:.2f} tilt={TILT_OFFSET_DEG:.2f}")
#         elif k==ord('p'):
#             save_cal()
#         elif k==ord('d'):
#             try:
#                 DEMO_DISTANCE_M = float(input("\nEnter demo distance meters (e.g., 2.0): ").strip())
#                 print(f"[SET] D={DEMO_DISTANCE_M:.2f} m")
#             except Exception as e: print("Bad input:", e)
#         elif k==ord('b'):
#             try:
#                 parts = input("\nEnter baseline bx,by,bz (m), e.g., 0.05,0.00,0.00: ").strip().split(',')
#                 BASELINE_BX_M,BASELINE_BY_M,BASELINE_BZ_M = map(float, parts[:3])
#                 print(f"[SET] bx={BASELINE_BX_M:.3f} by={BASELINE_BY_M:.3f} bz={BASELINE_BZ_M:.3f}")
#             except Exception as e: print("Bad input:", e)
#         elif k==ord('h'):
#             try:
#                 HFOV_DEG = float(input("\nHFOV degrees (e.g., 70): ").strip())
#                 VFOV_DEG = float(input("VFOV degrees (or 0 to auto by aspect): ").strip())
#                 print(f"[SET] HFOV={HFOV_DEG:.1f} VFOV={VFOV_DEG:.1f}")
#             except Exception as e: print("Bad input:", e)

# finally:
#     if ser:
#         set_laser(False); ser.write(b' '); time.sleep(0.05); ser.write(b'c'); ser.close()
#     cap.release(); cv2.destroyAllWindows()
#     print("Calibration closed.")



# servo_tracking.py
# Servo Auto-Tracking Laser Pointer with MediaPipe Pose — Distance-Aware (ABS A/B Angles)
# Python 3.11+ (64-bit)
# pip install mediapipe opencv-python numpy pyserial

import cv2
import mediapipe as mp
import time
import serial
import serial.tools.list_ports
import math
import sys

# ---------- Serial Setup ----------
def find_esp32_port():
    """Auto-detect ESP32 COM port."""
    ports = list(serial.tools.list_ports.comports())
    for port in ports:
        if any(k in port.description for k in ("CH340", "CP210", "USB")):
            return port.device
    return None

ESP32_PORT = find_esp32_port()  # or manually set e.g. 'COM5' (Windows) or '/dev/ttyUSB0' (Linux)
ESP32_BAUD = 115200

try:
    if ESP32_PORT is None:
        print("Warning: Could not auto-detect ESP32. Set ESP32_PORT manually.")
        ESP32_PORT = "COM3"  # <-- change if needed
    ser = serial.Serial(ESP32_PORT, ESP32_BAUD, timeout=0.1)
    time.sleep(2)  # allow ESP32 reset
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

# step mode (legacy) params
STEP_DEG = 5.0
SERVO_UPDATE_INTERVAL = 0.08
CONTINUOUS_UPDATE_INTERVAL = 0.05
last_servo_update = 0

# absolute mode (distance-aware)
DEMO_DISTANCE_M = 1.37      # set via 'd'
HFOV_DEG  = 70            # set via 'h' (VFOV auto if 0)
VFOV_DEG  = 0.0             # 0 = auto from aspect ratio
BASELINE_BX_M = 0.050       # set via 'b'  (+X right)
BASELINE_BY_M = 0.020       # (+Y up)
BASELINE_BZ_M = 0.070       # (+Z forward)
ABS_UPDATE_INTERVAL = 0.05  # 20 Hz
ANGLE_ALPHA = 0.35
SEND_EPS_DEG = 0.4
last_abs_send = 0
desired_pan = SERVO_CENTER
desired_tilt = SERVO_CENTER
use_absolute = True         # ABS A/B by default

# live state for HUD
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

# IMPORTANT: keep PC-side inversion False; handle polarity in firmware
invert_pan = False
invert_tilt = False

crosshair_size = None
crosshair_gap  = None

have_last = False
last_x, last_y = 0.0, 0.0
alpha_pix = 0.75

prev_t = time.time()
fps = 0.0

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
    """Back-project pixel->3D at depth D, shift by baseline, compute yaw/pitch -> servo angles."""
    hfov = HFOV_DEG
    vfov = (VFOV_DEG if VFOV_DEG > 0 else HFOV_DEG * (h / max(1.0, float(w))))

    fx = (w * 0.5) / math.tan(deg2rad(hfov * 0.5))
    fy = (h * 0.5) / math.tan(deg2rad(vfov * 0.5))
    cx, cy = w * 0.5, h * 0.5

    dx, dy = (x - cx), (y - cy)
    Xc = DEMO_DISTANCE_M * (dx / fx)
    Yc = DEMO_DISTANCE_M * (-dy / fy)  # image y down -> world y up
    Zc = DEMO_DISTANCE_M

    if mirror_enabled:
        Xc = -Xc

    # single consistent baseline subtraction (camera->laser)
    Xl = Xc - BASELINE_BX_M
    Yl = Yc - BASELINE_BY_M
    Zl = Zc - BASELINE_BZ_M

    yaw   = rad2deg(math.atan2(Xl, Zl))                  # +right
    pitch = rad2deg(math.atan2(Yl, math.hypot(Xl, Zl)))  # +up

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

# ---------- Camera ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

print("=" * 60)
print("Servo Auto-Tracking — Distance-Aware ABS Angles (A###/B###)")
print("Safety: Use Class II (<=1 mW) laser only, controlled indoor demo.")
print("=" * 60)
print("Hotkeys:")
print("  q quit     t auto on/off     u laser arm/disarm")
print("  c center   m mirror          o rotate 180°")
print("  k skeleton z dead-zone       x step/cont (step mode only)")
print("  d set distance D (meters)    h set HFOV/VFOV")
print("  b set baseline bx,by,bz (m)  g toggle ABS <-> STEP")
print("  p/l PC invert pan/tilt (avoid; do polarity in firmware)")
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
            c = head_center_from_pose(lm, w, h, mp_pose.PoseLandmark)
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
                            # legacy step nudge based on dead-zone (rarely needed now)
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

        tracking_status = "AUTO: ON" if auto_tracking else "AUTO: OFF"
        cv2.putText(frame, tracking_status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if auto_tracking else (128, 128, 128), 2, cv2.LINE_AA)

        cv2.putText(frame, f"Mode: {'ABS' if use_absolute else 'STEP'}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

        pan_pct = ((current_pan - SERVO_MIN_PAN) / (SERVO_MAX_PAN - SERVO_MIN_PAN)) * 100.0
        tilt_pct = ((current_tilt - SERVO_MIN_TILT) / (SERVO_MAX_TILT - SERVO_MIN_TILT)) * 100.0
        cv2.putText(frame, f"Pan: {current_pan:.0f}° ({pan_pct:.0f}%)", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Tilt: {current_tilt:.0f}° ({tilt_pct:.0f}%)", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"D={DEMO_DISTANCE_M:.2f}m  HFOV={HFOV_DEG:.1f}  "
                            f"bx={BASELINE_BX_M:.3f} by={BASELINE_BY_M:.3f} bz={BASELINE_BZ_M:.3f}",
                    (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"VFOV={'auto' if VFOV_DEG==0 else f'{VFOV_DEG:.1f}'}",
                    (10, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 2, cv2.LINE_AA)

        cv2.imshow("Servo Tracking (ABS)", frame)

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
        elif key == ord('x'):
            print("Note: x toggles STEP/CONTINUOUS only used in STEP mode")
        elif key == ord(' '):
            stop_servos()
        elif key == ord('c'):
            center_servos()
        elif key == ord(']'):
            crosshair_size = min(200, (crosshair_size or 30) + 2)
        elif key == ord('['):
            crosshair_size = max(6, (crosshair_size or 30) - 2)
        elif key == ord("'"):
            crosshair_gap = min(200, (crosshair_gap or 10) + 1)
        elif key == ord(';'):
            crosshair_gap = max(2, (crosshair_gap or 10) - 1)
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
                HFOV_DEG = hf; VFOV_DEG = vf
                print(f"[SET] HFOV={HFOV_DEG:.1f}  VFOV={'auto' if VFOV_DEG==0 else f'{VFOV_DEG:.1f}'}")
            except Exception as e:
                print("Bad input:", e)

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
