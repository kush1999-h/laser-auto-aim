# # pose_crosshair.py / aim.py
# # Python 3.11+ (64-bit)
# # pip install mediapipe opencv-python

# import cv2
# import mediapipe as mp
# import time

# # ---------- Crosshair drawing ----------
# def draw_crosshair(img, center, size=30, gap=10, color=(0, 255, 0), thickness=2):
#     """Draw a reticle centered at (x, y)."""
#     x, y = int(center[0]), int(center[1])
#     # Up
#     cv2.line(img, (x, y - gap - size), (x, y - gap), color, thickness, cv2.LINE_AA)
#     # Down
#     cv2.line(img, (x, y + gap + size), (x, y + gap), color, thickness, cv2.LINE_AA)
#     # Left
#     cv2.line(img, (x - gap - size, y), (x - gap, y), color, thickness, cv2.LINE_AA)
#     # Right
#     cv2.line(img, (x + gap + size, y), (x + gap, y), color, thickness, cv2.LINE_AA)
#     # Center dot
#     cv2.circle(img, (x, y), max(1, thickness), color, -1, cv2.LINE_AA)

# # ---------- Helpers ----------
# def landmark_visible(lm, idx, thresh=0.5):
#     v = lm[idx].visibility
#     return (0.0 <= v <= 1.0) and (v >= thresh)

# def head_center_from_pose(lm, w, h, pose_enum):
#     """Prefer eye center; fallback to nose. Returns (x, y) or None."""
#     NOSE = pose_enum.NOSE.value
#     L_EYE = pose_enum.LEFT_EYE.value
#     R_EYE = pose_enum.RIGHT_EYE.value

#     if landmark_visible(lm, L_EYE) and landmark_visible(lm, R_EYE):
#         x = (lm[L_EYE].x + lm[R_EYE].x) * 0.5 * w
#         y = (lm[L_EYE].y + lm[R_EYE].y) * 0.5 * h
#         return (x, y)
#     if landmark_visible(lm, NOSE, 0.3):
#         return (lm[NOSE].x * w, lm[NOSE].y * h)
#     return None

# # ---------- Setup ----------
# mp_pose = mp.solutions.pose
# mp_drawing = mp.solutions.drawing_utils

# pose = mp_pose.Pose(
#     model_complexity=1,
#     min_detection_confidence=0.7,
#     min_tracking_confidence=0.7
# )

# # On some Windows cameras, CAP_DSHOW helps open the device reliably
# cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# if not cap.isOpened():
#     # try default if CAP_DSHOW fails on your setup
#     cap = cv2.VideoCapture(0)
#     if not cap.isOpened():
#         raise RuntimeError("Could not open webcam. Try a different index (1, 2, ...)")

# show_skeleton = True
# mirror = True

# # Crosshair params (scaled once we know frame size)
# crosshair_size = None
# crosshair_gap = None

# # Exponential smoothing for crosshair position
# have_last = False
# last_x, last_y = 0.0, 0.0
# alpha = 0.75  # 0.0 = no smoothing, 0.95 = very smooth (more lag)

# prev_t = time.time()
# fps = 0.0

# try:
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # Rotate 180 degrees to fix upside down camera
#         frame = cv2.rotate(frame, cv2.ROTATE_180)

#         if mirror:
#             frame = cv2.flip(frame, 1)

#         h, w = frame.shape[:2]
#         if crosshair_size is None:
#             # scale with frame size
#             crosshair_size = max(16, int(0.04 * min(w, h)))
#             crosshair_gap  = max(6,  crosshair_size // 3)

#         # MediaPipe expects RGB
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         rgb.flags.writeable = False
#         results = pose.process(rgb)
#         rgb.flags.writeable = True

#         center = None
#         if results.pose_landmarks:
#             lm = results.pose_landmarks.landmark
#             c = head_center_from_pose(lm, w, h, mp_pose.PoseLandmark)
#             if c is not None:
#                 x, y = c
#                 if have_last:
#                     x = alpha * last_x + (1 - alpha) * x
#                     y = alpha * last_y + (1 - alpha) * y
#                 last_x, last_y = x, y
#                 have_last = True
#                 center = (x, y)

#             if show_skeleton:
#                 # Use simple DrawingSpec objects for both landmarks and connections.
#                 # This avoids style-dict lookups that caused your KeyError.
#                 mp_drawing.draw_landmarks(
#                     frame,
#                     results.pose_landmarks,
#                     mp_pose.POSE_CONNECTIONS,
#                     landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
#                     connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2)
#                 )
#         else:
#             # keep last point briefly to avoid popping
#             if have_last:
#                 center = (last_x, last_y)

#         # Draw crosshair if we have a target
#         if center is not None:
#             draw_crosshair(
#                 frame,
#                 center=center,
#                 size=crosshair_size,
#                 gap=crosshair_gap,
#                 color=(0, 255, 0),
#                 thickness=2
#             )

#         # FPS display
#         now = time.time()
#         dt = now - prev_t
#         prev_t = now
#         if dt > 0:
#             fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

#         cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
#         cv2.putText(frame, "[q] quit  [k] skeleton  [m] mirror  [ ] size  [';'] gap",
#                     (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

#         cv2.imshow("MediaPipe Pose - Head Crosshair", frame)
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break
#         elif key == ord('k'):
#             show_skeleton = not show_skeleton
#         elif key == ord('m'):
#             mirror = not mirror
#         elif key == ord(']'):
#             crosshair_size = min(200, crosshair_size + 2)
#         elif key == ord('['):
#             crosshair_size = max(6, crosshair_size - 2)
#         elif key == ord("'"):  # increase gap
#             crosshair_gap = min(200, crosshair_gap + 1)
#         elif key == ord(';'):  # decrease gap
#             crosshair_gap = max(2, crosshair_gap - 1)

# finally:
#     cap.release()
#     cv2.destroyAllWindows()
#     pose.close()

# Enhanced Aim Tracker
# Python 3.11+ (64-bit)
# pip install mediapipe opencv-python numpy

import cv2
import mediapipe as mp
import time
import numpy as np
from collections import deque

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
    # Corner markers
    corner_len = size // 4
    # Top-left
    cv2.line(img, (x - half, y - half), (x - half + corner_len, y - half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x - half, y - half), (x - half, y - half + corner_len), color, thickness + 1, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x + half, y - half), (x + half - corner_len, y - half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x + half, y - half), (x + half, y - half + corner_len), color, thickness + 1, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x - half, y + half), (x - half + corner_len, y + half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x - half, y + half), (x - half, y + half - corner_len), color, thickness + 1, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x + half, y + half), (x + half - corner_len, y + half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x + half, y + half), (x + half, y + half - corner_len), color, thickness + 1, cv2.LINE_AA)

def draw_motion_trail(img, trail, color=(255, 100, 255)):
    """Draw motion trail from position history."""
    if len(trail) < 2:
        return
    points = np.array(trail, dtype=np.int32)
    for i in range(len(points) - 1):
        alpha = i / len(points)
        thickness = int(1 + alpha * 2)
        cv2.line(img, tuple(points[i]), tuple(points[i + 1]), color, thickness, cv2.LINE_AA)

def calculate_velocity(trail, fps):
    """Calculate target velocity in pixels/second."""
    if len(trail) < 2:
        return (0, 0), 0
    
    p1 = np.array(trail[-1])
    p2 = np.array(trail[-2])
    dx, dy = p1 - p2
    speed = np.sqrt(dx**2 + dy**2) * fps
    return (dx * fps, dy * fps), speed

def draw_lead_indicator(img, current_pos, velocity, lead_time=0.2, color=(255, 255, 0)):
    """Draw predicted position based on velocity."""
    if velocity[0] == 0 and velocity[1] == 0:
        return
    
    vx, vy = velocity
    pred_x = int(current_pos[0] + vx * lead_time)
    pred_y = int(current_pos[1] + vy * lead_time)
    
    # Draw line from current to predicted
    cv2.line(img, 
             (int(current_pos[0]), int(current_pos[1])),
             (pred_x, pred_y),
             color, 2, cv2.LINE_AA)
    
    # Draw predicted position circle
    cv2.circle(img, (pred_x, pred_y), 8, color, 2, cv2.LINE_AA)
    cv2.circle(img, (pred_x, pred_y), 3, color, -1, cv2.LINE_AA)

def draw_distance_from_center(img, center, frame_center, color=(0, 200, 255)):
    """Draw line and distance from screen center to target."""
    h, w = img.shape[:2]
    fx, fy = w // 2, h // 2
    tx, ty = int(center[0]), int(center[1])
    
    # Draw line
    cv2.line(img, (fx, fy), (tx, ty), color, 1, cv2.LINE_AA)
    
    # Calculate distance
    dist = np.sqrt((tx - fx)**2 + (ty - fy)**2)
    mid_x, mid_y = (fx + tx) // 2, (fy + ty) // 2
    
    # Draw distance text
    cv2.putText(img, f"{dist:.0f}px", (mid_x + 10, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    
    return dist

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
        raise RuntimeError("Could not open webcam. Try a different index (1, 2, ...)")

# Feature toggles
show_skeleton = True
show_crosshair = True
show_target_box = True
show_trail = True
show_velocity = True
show_lead_indicator = True
show_center_distance = True
mirror = True

# Crosshair params
crosshair_size = None
crosshair_gap = None

# Smoothing
have_last = False
last_x, last_y = 0.0, 0.0
alpha = 0.75

# Motion tracking
motion_trail = deque(maxlen=30)  # Store last 30 positions
current_velocity = (0, 0)
current_speed = 0

# Timing
prev_t = time.time()
fps = 0.0

# Stats
total_frames = 0
locked_frames = 0

print("=" * 50)
print("ENHANCED AIM TRACKER")
print("=" * 50)
print("Controls:")
print("  q - Quit")
print("  k - Toggle skeleton")
print("  m - Toggle mirror")
print("  c - Toggle crosshair")
print("  b - Toggle target box")
print("  t - Toggle motion trail")
print("  v - Toggle velocity display")
print("  l - Toggle lead indicator")
print("  d - Toggle center distance")
print("  [ ] - Crosshair size")
print("  ; ' - Crosshair gap")
print("  r - Reset stats")
print("=" * 50)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # frame = cv2.rotate(frame, cv2.ROTATE_180)

        # if mirror:
        #     frame = cv2.flip(frame, 1)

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
                locked_frames += 1
                
                # Update motion trail
                motion_trail.append((int(x), int(y)))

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

        # Calculate velocity
        if len(motion_trail) >= 2:
            current_velocity, current_speed = calculate_velocity(motion_trail, fps)

        # Draw screen center crosshair
        frame_center = (w // 2, h // 2)
        cv2.drawMarker(frame, frame_center, (128, 128, 128), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

        # Draw tracking elements
        if center is not None:
            if show_trail and len(motion_trail) > 1:
                draw_motion_trail(frame, motion_trail)
            
            if show_target_box:
                draw_target_box(frame, center, size=80, color=(0, 255, 255) if target_locked else (100, 100, 100))
            
            if show_crosshair:
                color = (0, 255, 0) if target_locked else (100, 100, 100)
                draw_crosshair(frame, center, crosshair_size, crosshair_gap, color, 2)
            
            if show_lead_indicator and current_speed > 10:
                draw_lead_indicator(frame, center, current_velocity, lead_time=0.15)
            
            if show_center_distance:
                dist = draw_distance_from_center(frame, center, frame_center)

        # FPS and stats
        total_frames += 1
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        # HUD
        lock_rate = (locked_frames / total_frames * 100) if total_frames > 0 else 0
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        
        status_color = (0, 255, 0) if target_locked else (0, 0, 255)
        status_text = "LOCKED" if target_locked else "SEARCHING"
        cv2.putText(frame, status_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)
        
        if show_velocity and current_speed > 1:
            cv2.putText(frame, f"Speed: {current_speed:.1f} px/s", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        
        cv2.putText(frame, f"Lock Rate: {lock_rate:.1f}%", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Enhanced Aim Tracker", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('k'):
            show_skeleton = not show_skeleton
        elif key == ord('m'):
            mirror = not mirror
        elif key == ord('c'):
            show_crosshair = not show_crosshair
        elif key == ord('b'):
            show_target_box = not show_target_box
        elif key == ord('t'):
            show_trail = not show_trail
        elif key == ord('v'):
            show_velocity = not show_velocity
        elif key == ord('l'):
            show_lead_indicator = not show_lead_indicator
        elif key == ord('d'):
            show_center_distance = not show_center_distance
        elif key == ord(']'):
            crosshair_size = min(200, crosshair_size + 2)
        elif key == ord('['):
            crosshair_size = max(6, crosshair_size - 2)
        elif key == ord("'"):
            crosshair_gap = min(200, crosshair_gap + 1)
        elif key == ord(';'):
            crosshair_gap = max(2, crosshair_gap - 1)
        elif key == ord('r'):
            total_frames = 0
            locked_frames = 0
            motion_trail.clear()
            print("Stats reset!")

finally:
    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    print(f"\nFinal Stats:")
    print(f"Total Frames: {total_frames}")
    print(f"Locked Frames: {locked_frames}")
    print(f"Lock Rate: {(locked_frames/total_frames*100) if total_frames > 0 else 0:.1f}%")