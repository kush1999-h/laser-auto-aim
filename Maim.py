# Multi-Person Aim Tracker with Target Switching
# pip install mediapipe opencv-python numpy ultralytics

import cv2
import numpy as np
from collections import deque
import time
from pathlib import Path

import mediapipe as mp
from ultralytics import YOLO

# ---------- Drawing Functions ----------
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
    cv2.line(img, (x - half, y - half), (x - half + corner_len, y - half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x - half, y - half), (x - half, y - half + corner_len), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x + half, y - half), (x + half - corner_len, y - half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x + half, y - half), (x + half, y - half + corner_len), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x - half, y + half), (x - half + corner_len, y + half), color, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (x - half, y + half), (x - half, y + half - corner_len), color, thickness + 1, cv2.LINE_AA)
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
    
    cv2.line(img, 
             (int(current_pos[0]), int(current_pos[1])),
             (pred_x, pred_y),
             color, 2, cv2.LINE_AA)
    
    cv2.circle(img, (pred_x, pred_y), 8, color, 2, cv2.LINE_AA)
    cv2.circle(img, (pred_x, pred_y), 3, color, -1, cv2.LINE_AA)

def draw_distance_from_center(img, center, frame_center, color=(0, 200, 255)):
    """Draw line and distance from screen center to target."""
    h, w = img.shape[:2]
    fx, fy = frame_center
    tx, ty = int(center[0]), int(center[1])
    
    cv2.line(img, (fx, fy), (tx, ty), color, 1, cv2.LINE_AA)
    
    dist = np.sqrt((tx - fx)**2 + (ty - fy)**2)
    mid_x, mid_y = (fx + tx) // 2, (fy + ty) // 2
    
    cv2.putText(img, f"{dist:.0f}px", (mid_x + 10, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    
    return dist

# ---------- Person Tracker Class ----------
class PersonTracker:
    def __init__(self, track_id, position, recognized_name=None):
        self.id = track_id
        self.position = position
        self.trail = deque(maxlen=30)
        self.trail.append((int(position[0]), int(position[1])))
        self.velocity = (0, 0)
        self.speed = 0
        self.last_seen = time.time()
        self.recognized_name = recognized_name
        
    def update(self, position, fps, recognized_name=None):
        """Update person with new position."""
        self.position = position
        self.trail.append((int(position[0]), int(position[1])))
        self.last_seen = time.time()
        
        if len(self.trail) >= 2:
            self.velocity, self.speed = calculate_velocity(self.trail, fps)
        
        if recognized_name:
            self.recognized_name = recognized_name

# ---------- Face Recognition Helpers ----------
KNOWN_FACES_DIR = Path("known_faces")
FACE_MATCH_MARGIN = 25
FACE_RECOGNITION_THRESHOLD = 0.20  # Smaller = stricter match (cosine distance)
FACE_SIMILARITY_MIN = 0.83         # Minimum cosine similarity to accept a match
FACE_SECOND_BEST_MARGIN = 0.05     # Best match must beat second best by this margin
FACE_RECOGNITION_DOWNSCALE = 0.7


def compute_face_embedding_from_landmarks(landmarks):
    """Create a normalized embedding from MediaPipe FaceMesh landmarks."""
    coords = np.array([(lm.x, lm.y, lm.z) for lm in landmarks.landmark], dtype=np.float32)
    mean = coords.mean(axis=0, keepdims=True)
    std = coords.std(axis=0, keepdims=True) + 1e-6
    normalized = (coords - mean) / std
    flat = normalized.flatten()
    norm = np.linalg.norm(flat) + 1e-6
    return flat / norm


def bounding_box_from_landmarks(landmarks, image_shape, scale_factor=1.0):
    """Convert normalized landmarks to a pixel bounding box."""
    h, w = image_shape[:2]
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]
    left = int(max(min(xs) * w * scale_factor, 0))
    right = int(min(max(xs) * w * scale_factor, w * scale_factor - 1))
    top = int(max(min(ys) * h * scale_factor, 0))
    bottom = int(min(max(ys) * h * scale_factor, h * scale_factor - 1))
    return left, top, right, bottom


def load_known_faces(directory):
    """Load face embeddings from reference images using MediaPipe FaceMesh."""
    embeddings = []
    names = []
    directory = Path(directory)
    if not directory.exists():
        return embeddings, names

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5
    )

    for image_path in directory.glob("*"):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[Face Recognition] Could not read {image_path.name}, skipping.")
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            print(f"[Face Recognition] No face found in {image_path.name}, skipping.")
            continue

        embedding = compute_face_embedding_from_landmarks(results.multi_face_landmarks[0])
        embeddings.append(embedding)
        names.append(image_path.stem)

    face_mesh.close()
    return embeddings, names


def detect_known_faces(frame, known_embeddings, known_names, face_mesh):
    """Return recognized face bounding boxes for the current frame."""
    if not known_embeddings or face_mesh is None:
        return []

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    scale = 1.0
    processed_frame = rgb_frame

    if 0 < FACE_RECOGNITION_DOWNSCALE < 1.0:
        processed_frame = cv2.resize(
            rgb_frame, (0, 0),
            fx=FACE_RECOGNITION_DOWNSCALE,
            fy=FACE_RECOGNITION_DOWNSCALE,
            interpolation=cv2.INTER_LINEAR
        )
        scale = 1.0 / FACE_RECOGNITION_DOWNSCALE

    results = face_mesh.process(processed_frame)
    if not results.multi_face_landmarks:
        return []

    recognized = []
    for face_landmarks in results.multi_face_landmarks:
        embedding = compute_face_embedding_from_landmarks(face_landmarks)
        similarities = [np.dot(embedding, ref) for ref in known_embeddings]
        if not similarities:
            continue

        # Aggregate by person name to reduce accidental matches when multiple photos exist
        name_scores = {}
        for sim, name in zip(similarities, known_names):
            name_scores.setdefault(name, []).append(sim)

        # Best score per person
        best_per_name = {name: max(sims) for name, sims in name_scores.items()}
        best_name, best_sim = max(best_per_name.items(), key=lambda kv: kv[1])
        distance = 1.0 - best_sim  # Cosine distance on normalized vectors

        # Runner-up score (best score from any other name)
        other_sims = [score for name, score in best_per_name.items() if name != best_name]
        second_best_sim = max(other_sims) if other_sims else -1.0

        if (best_sim >= FACE_SIMILARITY_MIN and
                distance <= FACE_RECOGNITION_THRESHOLD and
                (best_sim - second_best_sim) >= FACE_SECOND_BEST_MARGIN):
            bbox = bounding_box_from_landmarks(face_landmarks, processed_frame.shape, scale)
            recognized.append({
                "name": best_name,
                "bbox": bbox
            })

    return recognized


def match_face_to_detection(position, recognized_faces, margin=FACE_MATCH_MARGIN):
    """Return the recognized name that overlaps the provided position."""
    if not recognized_faces:
        return None

    x, y = position
    for face in recognized_faces:
        left, top, right, bottom = face["bbox"]
        if ((left - margin) <= x <= (right + margin) and
                (top - margin) <= y <= (bottom + margin)):
            return face["name"]
    return None

# ---------- Setup ----------
# Load YOLOv8 pose model for multi-person detection
model = YOLO('yolov8n-pose.pt')  # nano model for speed

known_face_embeddings, known_face_names = load_known_faces(KNOWN_FACES_DIR)
if known_face_embeddings:
    print(f"[Face Recognition] Loaded {len(known_face_names)} known face(s) from {KNOWN_FACES_DIR.resolve()}.")
else:
    print(f"[Face Recognition] No known faces in {KNOWN_FACES_DIR.resolve()}. Add reference photos to enable filtering.")
print("[Face Recognition] Using MediaPipe FaceMesh embeddings (no dlib required).")

mp_face_mesh = mp.solutions.face_mesh
face_mesh_stream = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=5,
    refine_landmarks=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

# Feature toggles
show_crosshair = True
show_target_box = True
show_trail = True
show_velocity = True
show_lead_indicator = True
show_center_distance = True
show_skeleton = True
mirror = True
upside_down = True

# Crosshair params
crosshair_size = None
crosshair_gap = None

# Person tracking
persons = {}  # Dictionary of PersonTracker objects
next_person_id = 0
person_timeout = 1.0
locked_index = 0  # Index of currently locked person

# Timing
prev_t = time.time()
fps = 0.0

# Stats
total_frames = 0
locked_frames = 0

print("=" * 60)
print("MULTI-PERSON AIM TRACKER WITH TARGET SWITCHING")
print("=" * 60)
print("Controls:")
print("  q       - Quit")
print("  m       - Toggle mirror")
print("  u       - Toggle upside-down view")
print("  c       - Toggle crosshair")
print("  b       - Toggle target box")
print("  t       - Toggle motion trail")
print("  v       - Toggle velocity display")
print("  l       - Toggle lead indicator")
print("  d       - Toggle center distance")
print("  k       - Toggle skeleton")
print("  ↑/↓     - Switch locked target (Up/Down arrows)")
print("  ←/→     - Switch locked target (Left/Right arrows)")
print("  [ ]     - Crosshair size")
print("  ; '     - Crosshair gap")
print("  r       - Reset stats")
print("=" * 60)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if upside_down:
            frame = cv2.rotate(frame, cv2.ROTATE_180)

        if mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        frame_center = (w // 2, h // 2)
        
        if crosshair_size is None:
            crosshair_size = max(16, int(0.04 * min(w, h)))
            crosshair_gap = max(6, crosshair_size // 3)

        recognized_faces = detect_known_faces(frame, known_face_embeddings, known_face_names, face_mesh_stream)

        # YOLO detection
        results = model.track(frame, persist=True, verbose=False, classes=[0])  # class 0 = person

        # FPS calculation
        now = time.time()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        # Process detections
        current_ids = set()
        detected_persons = []
        
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            
            # Get keypoints if available (pose model)
            if results[0].keypoints is not None:
                keypoints = results[0].keypoints.xy.cpu().numpy()
            else:
                keypoints = None
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                
                # Calculate head position
                if keypoints is not None and i < len(keypoints):
                    # Use nose keypoint (index 0) or average of eyes (1, 2)
                    kpts = keypoints[i]
                    if len(kpts) > 0:
                        # Try eyes first (indices 1, 2)
                        if kpts[1][0] > 0 and kpts[2][0] > 0:
                            head_x = (kpts[1][0] + kpts[2][0]) / 2
                            head_y = (kpts[1][1] + kpts[2][1]) / 2
                        # Fallback to nose (index 0)
                        elif kpts[0][0] > 0:
                            head_x, head_y = kpts[0][0], kpts[0][1]
                        else:
                            # Fallback to top center of bbox
                            head_x = (x1 + x2) / 2
                            head_y = y1 + (y2 - y1) * 0.15
                    else:
                        head_x = (x1 + x2) / 2
                        head_y = y1 + (y2 - y1) * 0.15
                else:
                    # No keypoints, use top of bounding box
                    head_x = (x1 + x2) / 2
                    head_y = y1 + (y2 - y1) * 0.15
                
                position = (head_x, head_y)
                recognized_name = match_face_to_detection(position, recognized_faces)
                detected_persons.append({
                    'position': position,
                    'bbox': (x1, y1, x2, y2),
                    'keypoints': keypoints[i] if keypoints is not None and i < len(keypoints) else None,
                    'recognized_name': recognized_name
                })

        # Update or create person trackers
        updated_ids = set()
        
        for person_data in detected_persons:
            position = person_data['position']
            recognized_name = person_data.get('recognized_name')
            
            # Find closest existing person or create new
            closest_id = None
            min_dist = 150  # Max distance threshold
            
            for pid, person in persons.items():
                dist = np.sqrt((person.position[0] - position[0])**2 + 
                             (person.position[1] - position[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    closest_id = pid
            
            if closest_id is not None:
                persons[closest_id].update(position, fps, recognized_name)
                updated_ids.add(closest_id)
                current_ids.add(closest_id)
            else:
                persons[next_person_id] = PersonTracker(next_person_id, position, recognized_name)
                persons[next_person_id].update(position, fps, recognized_name)
                updated_ids.add(next_person_id)
                current_ids.add(next_person_id)
                next_person_id += 1

        # Remove stale persons
        persons_to_remove = []
        for pid, person in persons.items():
            if pid not in updated_ids:
                if now - person.last_seen > person_timeout:
                    persons_to_remove.append(pid)
        
        for pid in persons_to_remove:
            del persons[pid]

        # Get sorted list of person IDs for switching
        person_list = sorted(persons.keys())
        lockable_ids = [pid for pid in person_list if not persons[pid].recognized_name]
        
        # Clamp locked_index
        if lockable_ids:
            locked_index = max(0, min(locked_index, len(lockable_ids) - 1))
            locked_id = lockable_ids[locked_index]
            locked_person = persons[locked_id]
        else:
            locked_person = None

        # Draw screen center marker
        cv2.drawMarker(frame, frame_center, (128, 128, 128), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

        for face in recognized_faces:
            left, top, right, bottom = face["bbox"]
            cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"SAFE: {face['name']}", (left, max(20, top - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2, cv2.LINE_AA)

        # Draw all persons
        for idx, (pid, person) in enumerate(sorted(persons.items())):
            is_locked = (person == locked_person)

            if person.recognized_name:
                x, y = int(person.position[0]), int(person.position[1])
                cv2.circle(frame, (x, y), 10, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 4, (255, 0, 0), -1, cv2.LINE_AA)
                cv2.putText(frame, f"SAFE: {person.recognized_name}", (x - 40, y - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2, cv2.LINE_AA)
                continue
            
            if is_locked:
                # Locked target: full visualization
                if show_trail and len(person.trail) > 1:
                    draw_motion_trail(frame, person.trail, (255, 100, 255))
                
                if show_target_box:
                    draw_target_box(frame, person.position, size=80, color=(0, 255, 255), thickness=3)
                
                if show_crosshair:
                    draw_crosshair(frame, person.position, crosshair_size, crosshair_gap, (0, 255, 0), 2)
                
                if show_lead_indicator and person.speed > 10:
                    draw_lead_indicator(frame, person.position, person.velocity, lead_time=0.15)
                
                if show_center_distance:
                    draw_distance_from_center(frame, person.position, frame_center)
                
                # Draw skeleton if available
                if show_skeleton and detected_persons:
                    for det in detected_persons:
                        if det['keypoints'] is not None:
                            kpts = det['keypoints']
                            # Check if this detection matches locked person
                            det_pos = det['position']
                            if np.sqrt((det_pos[0] - person.position[0])**2 + 
                                     (det_pos[1] - person.position[1])**2) < 50:
                                # Draw keypoints
                                for kp in kpts:
                                    if kp[0] > 0 and kp[1] > 0:
                                        cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, (0, 255, 0), -1)
                
                # Label
                x, y = int(person.position[0]), int(person.position[1])
                cv2.putText(frame, "LOCKED", (x - 30, y - 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                
                if show_velocity and person.speed > 1:
                    cv2.putText(frame, f"{person.speed:.0f} px/s", (x - 30, y + 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
                
                locked_frames += 1
            else:
                # Non-locked targets: just red dot
                x, y = int(person.position[0]), int(person.position[1])
                cv2.circle(frame, (x, y), 8, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 10, (0, 0, 255), 2, cv2.LINE_AA)

        total_frames += 1

        # HUD
        lock_rate = (locked_frames / total_frames * 100) if total_frames > 0 else 0
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        
        status_color = (0, 255, 0) if locked_person else (0, 0, 255)
        status_text = f"LOCKED [{len(persons)} detected]" if locked_person else "SEARCHING"
        cv2.putText(frame, status_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)
        
        if locked_person and len(lockable_ids) > 1:
            cv2.putText(frame, f"Target: {locked_index + 1}/{len(lockable_ids)}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2, cv2.LINE_AA)

        cv2.imshow("Multi-Person Aim Tracker", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            mirror = not mirror
        elif key == ord('u'):
            upside_down = not upside_down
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
        elif key == ord('k'):
            show_skeleton = not show_skeleton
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
            print("Stats reset!")
        # Arrow keys for target switching (handle different key code formats)
        # Up arrow - previous target
        elif key == 82 or key == 0 or key == 2490368:  # Up arrow (different systems)
            if lockable_ids and len(lockable_ids) > 1:
                locked_index = (locked_index - 1) % len(lockable_ids)
                print(f"[UP] Switched to target {locked_index + 1}/{len(lockable_ids)}")
        # Down arrow - next target
        elif key == 84 or key == 1 or key == 2621440:  # Down arrow
            if lockable_ids and len(lockable_ids) > 1:
                locked_index = (locked_index + 1) % len(lockable_ids)
                print(f"[DOWN] Switched to target {locked_index + 1}/{len(lockable_ids)}")
        # Left arrow - previous target
        elif key == 81 or key == 2 or key == 2424832:  # Left arrow
            if lockable_ids and len(lockable_ids) > 1:
                locked_index = (locked_index - 1) % len(lockable_ids)
                print(f"[LEFT] Switched to target {locked_index + 1}/{len(lockable_ids)}")
        # Right arrow - next target
        elif key == 83 or key == 3 or key == 2555904:  # Right arrow
            if lockable_ids and len(lockable_ids) > 1:
                locked_index = (locked_index + 1) % len(lockable_ids)
                print(f"[RIGHT] Switched to target {locked_index + 1}/{len(lockable_ids)}")

finally:
    if face_mesh_stream:
        face_mesh_stream.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal Stats:")
    print(f"Total Frames: {total_frames}")
    print(f"Locked Frames: {locked_frames}")
    print(f"Lock Rate: {(locked_frames/total_frames*100) if total_frames > 0 else 0:.1f}%")
