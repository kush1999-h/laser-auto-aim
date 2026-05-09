"""
Single-window servo tracking controller with integrated video preview and
collapsible controls. Builds on calibration logic while adding a richer
Tk-based UI for engage/disengage, laser control, and fire-mode feedback.
"""

import base64
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
import serial
import serial.tools.list_ports
import tkinter as tk
from tkinter import ttk

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:  # Pillow is optional; fallback uses PNG encoding.
    Image = None
    ImageTk = None
    PIL_AVAILABLE = False

try:
    from playsound import playsound
    PLAYSOUND_AVAILABLE = True
except Exception:  # playsound is optional for audible feedback.
    playsound = None
    PLAYSOUND_AVAILABLE = False

ESP32_BAUD = 115200
SERVO_MIN_PAN = 60.0
SERVO_MAX_PAN = 140.0
SERVO_MIN_TILT = 60.0
SERVO_MAX_TILT = 140.0
SERVO_CENTER = 90.0

STEP_DEG = 5.0
SERVO_UPDATE_INTERVAL = 0.08
CONTINUOUS_UPDATE_INTERVAL = 0.05
ABS_UPDATE_INTERVAL = 0.05
ANGLE_ALPHA = 0.35
SEND_EPS_DEG = 0.4
ALPHA_PIX = 0.75

WINDOW_TITLE = "Servo Tracking Control Panel"

SINGLE_FIRE_SOUND = "single_fire.mp3"  # customise with your file path
BURST_FIRE_SOUND = "burst_fire.mp3"

KNOWN_FACES_DIR = Path("known_faces")
FACE_MATCH_MARGIN = 25
FACE_RECOGNITION_THRESHOLD = 0.20  # Cosine distance (1 - similarity)
FACE_SIMILARITY_MIN = 0.83         # Minimum cosine similarity to accept a match
FACE_SECOND_BEST_MARGIN = 0.05     # Best match must beat second best by this margin
FACE_RECOGNITION_DOWNSCALE = 0.7


def find_esp32_port() -> Optional[str]:
    """Attempt to auto-detect the ESP32 serial device."""
    for port in serial.tools.list_ports.comports():
        description = port.description or ""
        if any(token in description for token in ("CH340", "CP210", "USB", "UART", "Silicon Labs")):
            return port.device
    return None

class ServoInterface:
    """Lightweight serial helper with simulation fallback."""

    def __init__(self, port: Optional[str] = None, baud: int = ESP32_BAUD):
        self.lock = threading.Lock()
        self.port = port
        self.baud = baud
        self.serial: Optional[serial.Serial] = None
        self.simulation = False
        self.laser_on = False
        self.last_pan = SERVO_CENTER
        self.last_tilt = SERVO_CENTER
        self._sim_warned = False
        self.connect()

    def _warn_sim(self, message: str) -> None:
        if not self._sim_warned:
            print(f"[SIM] {message}")
            self._sim_warned = True

    def connect(self) -> None:
        port = self.port or find_esp32_port()
        if port is None:
            self.simulation = True
            self.serial = None
            hint = "COM3" if sys.platform.startswith("win") else "/dev/ttyUSB0"
            self._warn_sim(f"ESP32 not detected. Using simulation mode (hint port: {hint}).")
            return
        try:
            self.serial = serial.Serial(port, self.baud, timeout=0.1)
            time.sleep(2.0)
            self.port = port
            self.simulation = False
            print(f"[SERVO] Connected to ESP32 on {port}")
        except Exception as exc:
            print(f"[SERVO] Could not open {port}: {exc}")
            self.serial = None
            self.simulation = True
            self._warn_sim("Falling back to simulation mode (no hardware control).")

    def is_connected(self) -> bool:
        return self.serial is not None

    def send_key(self, key: str) -> bool:
        if not key:
            return False
        if self.serial:
            try:
                with self.lock:
                    self.serial.write(key.encode())
                return True
            except Exception as exc:
                print(f"[SERVO] Key write failed: {exc}")
                return False
        return self.simulation

    def command_angles(self, pan_deg: float, tilt_deg: float) -> bool:
        success = False
        if self.serial:
            try:
                with self.lock:
                    self.serial.write(f"A{int(round(pan_deg))}\n".encode())
                    self.serial.write(f"B{int(round(tilt_deg))}\n".encode())
                success = True
            except Exception as exc:
                print(f"[SERVO] Angle write failed: {exc}")
        elif self.simulation:
            success = True
        if success:
            self.last_pan = pan_deg
            self.last_tilt = tilt_deg
        return success

    def stop(self) -> bool:
        ok = self.send_key(' ')
        if ok:
            print("[SERVO] Stop command sent")
        return ok

    def center(self) -> bool:
        ok = self.send_key('c')
        if ok or self.simulation:
            self.last_pan = SERVO_CENTER
            self.last_tilt = SERVO_CENTER
            print("[SERVO] Center command sent")
        return ok or self.simulation

    def set_laser(self, on: bool) -> bool:
        if self.laser_on == on:
            return True
        if self.serial:
            if not self.send_key('L' if on else 'l'):
                return False
        elif not self.simulation:
            return False
        self.laser_on = on
        print(f"[SERVO] Laser {'ON' if on else 'OFF'}")
        return True

    def close(self) -> None:
        if self.serial:
            try:
                with self.lock:
                    self.serial.close()
            except Exception:
                pass
            self.serial = None

class SharedState:
    """Thread-safe store of parameters shared between UI and worker."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._params: Dict[str, Any] = {
            "mirror": True,
            "rotate_180": True,
            "auto_tracking": True,
            "show_skeleton": True,
            "show_crosshair": True,
            "show_target_box": True,
            "show_dead_zone": True,
            "invert_pan": False,
            "invert_tilt": False,
            "use_absolute": True,
            "laser_requested": False,
            "demo_distance_m": 1.37,
            "hfov_deg": 70.0,
            "vfov_deg": 0.0,
            "vfov_auto": True,
            "baseline_bx": 0.050,
            "baseline_by": 0.020,
            "baseline_bz": 0.070,
            "dead_zone_ratio": 0.12,
            "crosshair_auto": True,
            "crosshair_size": 36.0,
            "crosshair_gap": 12.0,
            "target_mode": "CHEST",
            "chest_beta": 0.25,
            "fire_mode": "single",
            "running": True,
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._params)

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            for key, value in kwargs.items():
                if key == "vfov_auto":
                    self._params["vfov_auto"] = bool(value)
                    if value:
                        self._params["vfov_deg"] = 0.0
                    continue
                if key == "crosshair_auto":
                    self._params["crosshair_auto"] = bool(value)
                    continue
                if key == "dead_zone_ratio":
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    self._params["dead_zone_ratio"] = max(0.02, min(0.3, value))
                    continue
                if key in {"baseline_bx", "baseline_by", "baseline_bz",
                           "demo_distance_m", "hfov_deg", "vfov_deg"}:
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    self._params[key] = value
                    continue
                if key == "chest_beta":
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    self._params[key] = max(0.0, min(1.0, value))
                    continue
                if key in {"crosshair_size", "crosshair_gap"}:
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        continue
                    self._params[key] = max(2.0, min(300.0, value))
                    continue
                if key == "fire_mode":
                    self._params[key] = str(value).lower()
                    continue
                if key == "target_mode":
                    self._params[key] = str(value).upper()
                    continue
                if key in {"auto_tracking", "mirror", "rotate_180", "show_skeleton",
                           "show_crosshair", "show_target_box", "show_dead_zone",
                           "invert_pan", "invert_tilt", "laser_requested", "use_absolute",
                           "running"}:
                    self._params[key] = bool(value)
                    continue
                self._params[key] = value

    def stop(self) -> None:
        self.update(running=False)

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._params.get("running", False))

def landmark_visible(lm, idx: int, threshold: float = 0.5) -> bool:
    value = lm[idx].visibility
    return 0.0 <= value <= 1.0 and value >= threshold


def head_center_from_pose(lm, w: int, h: int, pose_enum) -> Optional[Tuple[float, float]]:
    nose = pose_enum.NOSE.value
    left_eye = pose_enum.LEFT_EYE.value
    right_eye = pose_enum.RIGHT_EYE.value
    if landmark_visible(lm, left_eye) and landmark_visible(lm, right_eye):
        x = (lm[left_eye].x + lm[right_eye].x) * 0.5 * w
        y = (lm[left_eye].y + lm[right_eye].y) * 0.5 * h
        return x, y
    if landmark_visible(lm, nose, 0.3):
        return lm[nose].x * w, lm[nose].y * h
    return None


def shoulder_mid_from_pose(lm, w: int, h: int, pose_enum, visibility: float = 0.5) -> Optional[Tuple[float, float]]:
    left_shoulder = pose_enum.LEFT_SHOULDER.value
    right_shoulder = pose_enum.RIGHT_SHOULDER.value
    if landmark_visible(lm, left_shoulder, visibility) and landmark_visible(lm, right_shoulder, visibility):
        x = (lm[left_shoulder].x + lm[right_shoulder].x) * 0.5 * w
        y = (lm[left_shoulder].y + lm[right_shoulder].y) * 0.5 * h
        return x, y
    return None


def hip_mid_from_pose(lm, w: int, h: int, pose_enum, visibility: float = 0.4) -> Optional[Tuple[float, float]]:
    left_hip = pose_enum.LEFT_HIP.value
    right_hip = pose_enum.RIGHT_HIP.value
    if landmark_visible(lm, left_hip, visibility) and landmark_visible(lm, right_hip, visibility):
        x = (lm[left_hip].x + lm[right_hip].x) * 0.5 * w
        y = (lm[left_hip].y + lm[right_hip].y) * 0.5 * h
        return x, y
    return None


def chest_center_from_pose(lm, w: int, h: int, pose_enum, beta: float = 0.25) -> Optional[Tuple[float, float]]:
    shoulders = shoulder_mid_from_pose(lm, w, h, pose_enum, visibility=0.5)
    hips = hip_mid_from_pose(lm, w, h, pose_enum, visibility=0.4)
    if shoulders and hips:
        x = shoulders[0] + beta * (hips[0] - shoulders[0])
        y = shoulders[1] + beta * (hips[1] - shoulders[1])
        return x, y
    if shoulders:
        return shoulders[0], shoulders[1] + 0.06 * h
    return head_center_from_pose(lm, w, h, pose_enum)


def target_point_from_pose(lm, w: int, h: int, pose_enum, mode: str = "CHEST", chest_beta: float = 0.25) -> Optional[Tuple[float, float]]:
    mode_upper = str(mode or "CHEST").upper()
    if mode_upper == "HEAD":
        return head_center_from_pose(lm, w, h, pose_enum)
    if mode_upper == "HIP":
        hip = hip_mid_from_pose(lm, w, h, pose_enum, visibility=0.4)
        if hip:
            return hip
        return chest_center_from_pose(lm, w, h, pose_enum, beta=chest_beta)
    return chest_center_from_pose(lm, w, h, pose_enum, beta=chest_beta)


def draw_crosshair(img, center: Tuple[float, float], size: int = 30, gap: int = 10,
                   color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> None:
    x, y = int(center[0]), int(center[1])
    cv2.line(img, (x, y - gap - size), (x, y - gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y + gap + size), (x, y + gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x - gap - size, y), (x - gap, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x + gap + size, y), (x + gap, y), color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x, y), max(1, thickness), color, -1, cv2.LINE_AA)


def draw_target_box(img, center: Tuple[float, float], size: int = 80,
                    color: Tuple[int, int, int] = (0, 255, 255), thickness: int = 2) -> None:
    x, y = int(center[0]), int(center[1])
    half = size // 2
    cv2.rectangle(img, (x - half, y - half), (x + half, y + half), color, thickness, cv2.LINE_AA)


def draw_dead_zone(img, w: int, h: int, ratio: float) -> None:
    ratio = max(0.02, min(0.45, ratio))
    dead_x = int(w * ratio)
    dead_y = int(h * ratio)
    center_x, center_y = w // 2, h // 2
    overlay = img.copy()
    cv2.rectangle(overlay, (center_x - dead_x, center_y - dead_y),
                  (center_x + dead_x, center_y + dead_y), (100, 100, 100), -1)
    cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
    cv2.rectangle(img, (center_x - dead_x, center_y - dead_y),
                  (center_x + dead_x, center_y + dead_y), (128, 128, 128), 2, cv2.LINE_AA)


def compute_face_embedding_from_landmarks(landmarks):
    """Create a normalized embedding from MediaPipe FaceMesh landmarks."""
    coords = []
    for lm in landmarks.landmark:
        coords.append((lm.x, lm.y, lm.z))
    coords_np = cv2.UMat(np.array(coords, dtype=np.float32)).get()
    mean = coords_np.mean(axis=0, keepdims=True)
    std = coords_np.std(axis=0, keepdims=True) + 1e-6
    normalized = (coords_np - mean) / std
    flat = normalized.flatten()
    norm = np.linalg.norm(flat) + 1e-6
    return flat / norm


def bounding_box_from_landmarks(landmarks, image_shape, scale_factor: float = 1.0):
    """Convert normalized landmarks to a pixel bounding box."""
    h, w = image_shape[:2]
    xs = [lm.x for lm in landmarks.landmark]
    ys = [lm.y for lm in landmarks.landmark]
    left = int(max(min(xs) * w * scale_factor, 0))
    right = int(min(max(xs) * w * scale_factor, w * scale_factor - 1))
    top = int(max(min(ys) * h * scale_factor, 0))
    bottom = int(min(max(ys) * h * scale_factor, h * scale_factor - 1))
    return left, top, right, bottom


def load_known_faces(directory: Path):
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


def match_face_to_detection(position, recognized_faces, margin: int = FACE_MATCH_MARGIN) -> Optional[str]:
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

class TrackingWorker(threading.Thread):
    """Background thread: camera capture, pose, servo control, telemetry."""

    def __init__(self,
                 state: SharedState,
                 servo: ServoInterface,
                 telemetry_queue: "queue.Queue[Dict[str, Any]]",
                 log_queue: "queue.Queue[str]",
                 command_queue: "queue.Queue[Tuple[str, Any]]",
                 frame_queue: "queue.Queue[Optional[Any]]"):
        super().__init__(daemon=True)
        self.state = state
        self.servo = servo
        self.telemetry_queue = telemetry_queue
        self.log_queue = log_queue
        self.command_queue = command_queue
        self.frame_queue = frame_queue

        self.desired_pan = SERVO_CENTER
        self.desired_tilt = SERVO_CENTER
        self.current_pan = SERVO_CENTER
        self.current_tilt = SERVO_CENTER
        self.last_abs_send = 0.0
        self.last_servo_update = 0.0
        self.servo_active = False
        self.laser_on = False
        self.have_last = False
        self.last_x = 0.0
        self.last_y = 0.0
        self.safe_face_present = False
        self.crosshair_size: Optional[int] = None
        self.crosshair_gap: Optional[int] = None
        self.fps = 0.0
        self.prev_time = time.time()
        self.status_interval = 0.2
        self.last_status_time = 0.0
        self.warned_no_pil = False

    def log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        try:
            self.log_queue.put_nowait(f"[{timestamp}] {message}")
        except queue.Full:
            try:
                _ = self.log_queue.get_nowait()
                self.log_queue.put_nowait(f"[{timestamp}] {message}")
            except Exception:
                pass

    def push_status(self, **kwargs: Any) -> None:
        payload: Dict[str, Any] = {
            "pan": self.current_pan,
            "tilt": self.current_tilt,
            "servo_active": self.servo_active,
            "laser_on": self.laser_on,
            "fps": self.fps,
        }
        payload.update(kwargs)
        try:
            self.telemetry_queue.put_nowait(payload)
        except queue.Full:
            try:
                _ = self.telemetry_queue.get_nowait()
                self.telemetry_queue.put_nowait(payload)
            except Exception:
                pass

    def process_commands(self) -> None:
        while True:
            try:
                cmd, payload = self.command_queue.get_nowait()
            except queue.Empty:
                break
            if cmd == "center":
                if self.servo.center():
                    self.desired_pan = SERVO_CENTER
                    self.desired_tilt = SERVO_CENTER
                    self.current_pan = SERVO_CENTER
                    self.current_tilt = SERVO_CENTER
                    self.servo_active = False
                    self.have_last = False
                    self.log("Servos centered.")
            elif cmd == "stop":
                if self.servo.stop():
                    self.servo_active = False
                    self.log("Stop command issued.")
            elif cmd == "recenter_filter":
                self.have_last = False
                self.log("Smoothing reset; next detection starts fresh.")
            elif cmd == "quit":
                try:
                    self.servo.center()
                except Exception:
                    pass
                self.desired_pan = SERVO_CENTER
                self.desired_tilt = SERVO_CENTER
                self.current_pan = SERVO_CENTER
                self.current_tilt = SERVO_CENTER
                self.servo_active = False
                self.have_last = False
                self.state.stop()
    @staticmethod
    def _open_camera() -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return None
        return cap

    def _pixels_to_angles(self, x: float, y: float, w: int, h: int, params: Dict[str, Any]) -> Tuple[float, float]:
        hfov = float(params.get("hfov_deg", 70.0))
        vfov = float(params.get("vfov_deg", 0.0))
        if params.get("vfov_auto", True) or vfov <= 0:
            vfov = hfov * (h / max(1.0, float(w)))
        fx = (w * 0.5) / math.tan(math.radians(hfov * 0.5))
        fy = (h * 0.5) / math.tan(math.radians(vfov * 0.5))
        cx = w * 0.5
        cy = h * 0.5
        dx = x - cx
        dy = y - cy
        distance = max(0.1, float(params.get("demo_distance_m", 1.0)))
        Xc = distance * (dx / fx)
        Yc = distance * (-dy / fy)
        Zc = distance
        if params.get("mirror", True):
            Xc = -Xc
        bx = float(params.get("baseline_bx", 0.05))
        by = float(params.get("baseline_by", 0.02))
        bz = float(params.get("baseline_bz", 0.07))
        Xl = Xc - bx
        Yl = Yc - by
        Zl = Zc - bz
        yaw = math.degrees(math.atan2(Xl, Zl))
        pitch = math.degrees(math.atan2(Yl, math.hypot(Xl, Zl)))
        pan_offset = yaw
        if params.get("invert_pan", False):
            pan_offset = -pan_offset
        tilt_offset = -pitch
        if params.get("invert_tilt", False):
            tilt_offset = -tilt_offset
        pan = SERVO_CENTER + pan_offset
        tilt = SERVO_CENTER + tilt_offset
        pan = max(SERVO_MIN_PAN, min(SERVO_MAX_PAN, pan))
        tilt = max(SERVO_MIN_TILT, min(SERVO_MAX_TILT, tilt))
        return pan, tilt

    def _publish_frame(self, frame: Optional[Any]) -> None:
        try:
            self.frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                _ = self.frame_queue.get_nowait()
                self.frame_queue.put_nowait(frame)
            except queue.Empty:
                pass
            except queue.Full:
                pass
    def run(self) -> None:
        mp_pose = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils
        mp_face_mesh = mp.solutions.face_mesh
        try:
            pose = mp_pose.Pose(model_complexity=1,
                                min_detection_confidence=0.7,
                                min_tracking_confidence=0.7)
        except Exception as exc:
            self.log(f"MediaPipe pose initialisation failed: {exc}")
            self.state.stop()
            return

        face_mesh_stream = None
        try:
            face_mesh_stream = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=5,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as exc:
            self.log(f"FaceMesh initialisation failed: {exc}")

        known_face_embeddings, known_face_names = load_known_faces(KNOWN_FACES_DIR)
        if known_face_embeddings:
            self.log(f"Loaded {len(known_face_names)} known face(s) from {KNOWN_FACES_DIR.resolve()}.")
        else:
            self.log(f"No known faces found in {KNOWN_FACES_DIR.resolve()}.")

        cap = self._open_camera()
        if cap is None:
            self.log("Could not open webcam.")
            pose.close()
            self.state.stop()
            return

        self.log("Tracking started. Adjust controls from the UI.")
        if not PIL_AVAILABLE and not self.warned_no_pil:
            self.log("Pillow not installed; using slower PNG conversion for video preview.")
            self.warned_no_pil = True

        try:
            while self.state.is_running():
                self.process_commands()
                params = self.state.snapshot()
                target_mode = str(params.get("target_mode", "CHEST")).upper()
                chest_beta = float(params.get("chest_beta", 0.25))
                if not params.get("running", True):
                    break

                requested_laser = params.get("laser_requested", False)
                if requested_laser != self.laser_on:
                    if self.servo.set_laser(requested_laser):
                        self.laser_on = requested_laser
                    else:
                        self.log("Laser command failed or not acknowledged.")
                        self.state.update(laser_requested=self.laser_on)

                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.02)
                    continue

                if params.get("rotate_180", True):
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                if params.get("mirror", True):
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]

                if params.get("crosshair_auto", True) or self.crosshair_size is None:
                    size = max(16, int(0.04 * min(w, h)))
                    gap = max(6, size // 3)
                    if params.get("crosshair_auto", True):
                        self.crosshair_size = size
                        self.crosshair_gap = gap
                if not params.get("crosshair_auto", True):
                    self.crosshair_size = max(6, int(params.get("crosshair_size", 36)))
                    self.crosshair_gap = max(2, int(params.get("crosshair_gap", 12)))

                recognized_faces = detect_known_faces(frame, known_face_embeddings, known_face_names, face_mesh_stream)
                safe_person_present = bool(recognized_faces)
                if safe_person_present != self.safe_face_present:
                    self.safe_face_present = safe_person_present
                    if safe_person_present:
                        self.log("Known face detected: servo disengaged and fire disabled.")
                    else:
                        self.log("Known face cleared: servo tracking restored.")

                auto_tracking_effective = params.get("auto_tracking", True) and not safe_person_present

                if safe_person_present and self.servo_active:
                    self.servo.stop()
                    self.servo_active = False

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True

                center: Optional[Tuple[float, float]] = None
                target_locked = False

                if results.pose_landmarks:
                    lm = results.pose_landmarks.landmark
                    candidate = target_point_from_pose(lm, w, h, mp_pose.PoseLandmark,
                                                       mode=target_mode, chest_beta=chest_beta)
                    center = candidate
                    if center:
                        x, y = center
                        if self.have_last:
                            x = ALPHA_PIX * self.last_x + (1.0 - ALPHA_PIX) * x
                            y = ALPHA_PIX * self.last_y + (1.0 - ALPHA_PIX) * y
                        self.last_x, self.last_y = x, y
                        self.have_last = True
                        center = (x, y)
                        target_locked = True
                        if auto_tracking_effective:
                            now = time.time()
                            if params.get("use_absolute", True):
                                if now - self.last_abs_send >= ABS_UPDATE_INTERVAL:
                                    pan, tilt = self._pixels_to_angles(x, y, w, h, params)
                                    self.desired_pan = ANGLE_ALPHA * self.desired_pan + (1.0 - ANGLE_ALPHA) * pan
                                    self.desired_tilt = ANGLE_ALPHA * self.desired_tilt + (1.0 - ANGLE_ALPHA) * tilt
                                    if (abs(self.desired_pan - self.current_pan) > SEND_EPS_DEG or
                                            abs(self.desired_tilt - self.current_tilt) > SEND_EPS_DEG):
                                        if self.servo.command_angles(self.desired_pan, self.desired_tilt):
                                            self.current_pan = self.desired_pan
                                            self.current_tilt = self.desired_tilt
                                            self.last_abs_send = now
                                            self.servo_active = True
                            else:
                                interval = CONTINUOUS_UPDATE_INTERVAL
                                if now - self.last_servo_update >= interval:
                                    cx = w / 2.0
                                    cy = h / 2.0
                                    ex = (x - cx) / (w / 2.0)
                                    ey = (y - cy) / (h / 2.0)
                                    if params.get("mirror", True):
                                        ex = -ex
                                    if params.get("invert_pan", False):
                                        ex = -ex
                                    if params.get("invert_tilt", False):
                                        ey = -ey
                                    ratio = params.get("dead_zone_ratio", 0.12)
                                    moved = False
                                    if abs(ex) >= ratio:
                                        self.servo.send_key('d' if ex > 0 else 'a')
                                        self.current_pan = max(
                                            SERVO_MIN_PAN,
                                            min(SERVO_MAX_PAN, self.current_pan + (STEP_DEG if ex > 0 else -STEP_DEG))
                                        )
                                        moved = True
                                    if abs(ey) >= ratio:
                                        self.servo.send_key('s' if ey > 0 else 'w')
                                        self.current_tilt = max(
                                            SERVO_MIN_TILT,
                                            min(SERVO_MAX_TILT,
                                                self.current_tilt + (-STEP_DEG if ey > 0 else STEP_DEG))
                                        )
                                        moved = True
                                    if moved:
                                        self.last_servo_update = now
                                        self.servo_active = True

                    if params.get("show_skeleton", True):
                        mp_drawing.draw_landmarks(
                            frame,
                            results.pose_landmarks,
                            mp_pose.POSE_CONNECTIONS,
                            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2),
                        )
                else:
                    if self.have_last:
                        center = (self.last_x, self.last_y)

                if params.get("show_dead_zone", True):
                    draw_dead_zone(frame, w, h, params.get("dead_zone_ratio", 0.12))

                frame_center = (w // 2, h // 2)
                cv2.drawMarker(frame, frame_center, (255, 255, 255), cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)

                # Draw safe faces and enforce no-target when present
                if recognized_faces:
                    for face in recognized_faces:
                        left, top, right, bottom = face["bbox"]
                        cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2, cv2.LINE_AA)
                        cv2.putText(frame, f"SAFE: {face['name']}", (left, max(20, top - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA)

                if safe_person_present:
                    target_locked = False
                    center = None
                    cv2.putText(frame, "SAFE PERSON - HOLD FIRE", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)

                if center and self.crosshair_size:
                    color = (0, 255, 0) if target_locked else (128, 128, 128)
                    if params.get("show_target_box", True):
                        draw_target_box(frame, center, size=80, color=color)
                    if params.get("show_crosshair", True):
                        draw_crosshair(frame, center, self.crosshair_size, self.crosshair_gap or 10, color, 2)
                    cv2.line(frame, frame_center, (int(center[0]), int(center[1])), (0, 255, 255), 1, cv2.LINE_AA)

                now = time.time()
                dt = now - self.prev_time
                self.prev_time = now
                if dt > 0:
                    self.fps = (0.9 * self.fps + 0.1 * (1.0 / dt)) if self.fps > 0 else (1.0 / dt)

                cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

                status_text = "SAFE HOLD" if safe_person_present else \
                              ("TRACKING" if (target_locked and auto_tracking_effective) else
                               ("LOCKED" if target_locked else "SEARCHING"))
                status_color = (255, 0, 0) if safe_person_present else ((0, 255, 0) if target_locked else (0, 0, 255))
                cv2.putText(frame, status_text, (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)

                auto_text = "SAFE HOLD" if safe_person_present else ("ENGAGED" if auto_tracking_effective else "IDLE")
                auto_color = (255, 0, 0) if safe_person_present else \
                    ((0, 255, 0) if auto_tracking_effective else (128, 128, 128))
                cv2.putText(frame, auto_text, (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, auto_color, 2, cv2.LINE_AA)

                mode_text = "Mode: ABS" if params.get("use_absolute", True) else "Mode: STEP"
                cv2.putText(frame, mode_text, (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

                pan_pct = (self.current_pan - SERVO_MIN_PAN) / (SERVO_MAX_PAN - SERVO_MIN_PAN)
                tilt_pct = (self.current_tilt - SERVO_MIN_TILT) / (SERVO_MAX_TILT - SERVO_MIN_TILT)
                cv2.putText(frame, f"Pan: {self.current_pan:.0f} deg ({pan_pct*100:.0f}%)", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Tilt: {self.current_tilt:.0f} deg ({tilt_pct*100:.0f}%)", (10, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                target_line = f"Target: {target_mode.title()}"
                if target_mode == "CHEST":
                    target_line += f"  beta={chest_beta:.2f}"
                elif target_mode == "HIP":
                    target_line += "  (hips)"
                cv2.putText(frame, target_line, (10, 210),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

                cv2.putText(
                    frame,
                    f"D={params.get('demo_distance_m', 1.0):.2f} m  "
                    f"HFOV={params.get('hfov_deg', 70.0):.1f}  "
                    f"bx={params.get('baseline_bx', 0.05):.3f} "
                    f"by={params.get('baseline_by', 0.02):.3f} "
                    f"bz={params.get('baseline_bz', 0.07):.3f}",
                    (10, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA,
                )
                vfov_text = "auto" if params.get("vfov_auto", True) or params.get("vfov_deg", 0.0) <= 0 else \
                            f"{params.get('vfov_deg', 0.0):.1f}"
                cv2.putText(frame, f"VFOV={vfov_text}", (10, 265),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2, cv2.LINE_AA)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._publish_frame(frame_rgb.copy())
                if now - self.last_status_time >= self.status_interval:
                    self.push_status(target_locked=target_locked,
                                     use_absolute=params.get("use_absolute", True),
                                     auto_tracking=auto_tracking_effective,
                                     safe_person_present=safe_person_present,
                                     servo_connected=self.servo.is_connected(),
                                     simulation=self.servo.simulation,
                                     target_mode=target_mode,
                                     chest_beta=chest_beta)
                    self.last_status_time = now
        except Exception as exc:
            self.log(f"Tracking loop error: {exc}")
        finally:
            cap.release()
            try:
                pose.close()
            except Exception:
                pass
            try:
                if face_mesh_stream:
                    face_mesh_stream.close()
            except Exception:
                pass
            if self.laser_on:
                self.servo.set_laser(False)
                self.laser_on = False
            try:
                self.servo.center()
            except Exception:
                pass
            self.desired_pan = SERVO_CENTER
            self.desired_tilt = SERVO_CENTER
            self.current_pan = SERVO_CENTER
            self.current_tilt = SERVO_CENTER
            self.have_last = False
            self.servo_active = False
            self._publish_frame(None)
            snap = self.state.snapshot()
            self.push_status(target_locked=False,
                             auto_tracking=False,
                             use_absolute=snap.get("use_absolute", True),
                             safe_person_present=False,
                             servo_connected=self.servo.is_connected(),
                             simulation=self.servo.simulation,
                             target_mode=snap.get("target_mode", "CHEST"),
                             chest_beta=snap.get("chest_beta", 0.25))
            self.log("Tracking stopped.")

class ControlPanel(tk.Tk):
    """Single-window UI with video on the left and controls on the right."""

    def __init__(self,
                 state: SharedState,
                 servo: ServoInterface,
                 worker: TrackingWorker,
                 telemetry_queue: "queue.Queue[Dict[str, Any]]",
                 log_queue: "queue.Queue[str]",
                 command_queue: "queue.Queue[Tuple[str, Any]]",
                 frame_queue: "queue.Queue[Optional[Any]]"):
        super().__init__()
        self.state = state
        self.servo = servo
        self.worker = worker
        self.telemetry_queue = telemetry_queue
        self.log_queue = log_queue
        self.command_queue = command_queue
        self.frame_queue = frame_queue

        self._video_image: Optional[tk.PhotoImage] = None
        self.controls_visible = True
        self._sound_warning_sent = False
        self._current_target_locked = False
        self._safe_person_present = False

        snapshot = state.snapshot()
        self.engaged_var = tk.BooleanVar(value=snapshot.get("auto_tracking", True))
        self.laser_active = tk.BooleanVar(value=snapshot.get("laser_requested", False))
        self.fire_mode_var = tk.StringVar(value=snapshot.get("fire_mode", "single"))

        self.title(WINDOW_TITLE)
        self.columnconfigure(0, weight=75)
        self.columnconfigure(1, weight=25)
        self.rowconfigure(1, weight=1)

        self._build_ui()
        self._update_column_weights()
        self._poll_queues()
        self._update_video()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
    def _build_ui(self) -> None:
        params = self.state.snapshot()
        self.target_mode_var = tk.StringVar(value=str(params.get("target_mode", "CHEST")).upper())
        self.chest_beta_var = tk.DoubleVar(value=float(params.get("chest_beta", 0.25)))
        self.chest_beta_label_var = tk.StringVar(value=f"{self.chest_beta_var.get():.2f}")
        self._updating_target_mode = False
        self._updating_chest_beta = False

        top_bar = ttk.Frame(self)
        top_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(8, 0))
        top_bar.columnconfigure(0, weight=1)
        self.toggle_controls_btn = ttk.Button(top_bar, text="Hide Controls", command=self._toggle_controls)
        self.toggle_controls_btn.grid(row=0, column=1, sticky="e")

        video_container = ttk.Frame(self)
        video_container.grid(row=1, column=0, sticky="nsew")
        video_container.columnconfigure(0, weight=1)
        video_container.rowconfigure(0, weight=1)
        self.video_label = ttk.Label(video_container, text="Waiting for video...", anchor="center")
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        self.right_column = ttk.Frame(self)
        self.right_column.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)
        self.right_column.columnconfigure(0, weight=1)
        self.right_column.rowconfigure(0, weight=1)

        controls_container = ttk.Frame(self.right_column)
        controls_container.grid(row=0, column=0, sticky="nsew")
        controls_container.columnconfigure(0, weight=1)
        controls_container.rowconfigure(0, weight=1)

        self.controls_canvas = tk.Canvas(controls_container, highlightthickness=0)
        self.controls_canvas.grid(row=0, column=0, sticky="nsew")
        controls_scrollbar = ttk.Scrollbar(controls_container, orient="vertical", command=self.controls_canvas.yview)
        controls_scrollbar.grid(row=0, column=1, sticky="ns")
        self.controls_canvas.configure(yscrollcommand=controls_scrollbar.set)

        self.controls_frame = ttk.Frame(self.controls_canvas)
        self.controls_window = self.controls_canvas.create_window((0, 0), window=self.controls_frame, anchor="nw")
        self.controls_frame.bind(
            "<Configure>",
            lambda event: self.controls_canvas.configure(scrollregion=self.controls_canvas.bbox("all"))
        )
        self.controls_canvas.bind(
            "<Configure>",
            lambda event: self.controls_canvas.itemconfigure(self.controls_window, width=event.width)
        )
        self.controls_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        self.controls_frame.columnconfigure(0, weight=1)
        self.controls_frame.rowconfigure(1, weight=1)
        self.controls_frame.rowconfigure(2, weight=1)

        status_frame = ttk.LabelFrame(self.controls_frame, text="Status")
        status_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for col in range(2):
            status_frame.columnconfigure(col, weight=1)

        self.servo_status_var = tk.StringVar(
            value="Connected" if self.servo.is_connected() else ("Simulation" if self.servo.simulation else "Disconnected"))
        self.fps_var = tk.StringVar(value="--.-")
        self.pan_var = tk.StringVar(value="90.0")
        self.tilt_var = tk.StringVar(value="90.0")
        self.target_status_var = tk.StringVar(value="SEARCHING")
        self.mode_summary_var = tk.StringVar(value="ABS (A/B angles)")

        ttk.Label(status_frame, text="Servo:").grid(row=0, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.servo_status_var).grid(row=0, column=1, sticky="w")
        ttk.Label(status_frame, text="FPS:").grid(row=1, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.fps_var).grid(row=1, column=1, sticky="w")
        ttk.Label(status_frame, text="Pan deg:").grid(row=2, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.pan_var).grid(row=2, column=1, sticky="w")
        ttk.Label(status_frame, text="Tilt deg:").grid(row=3, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.tilt_var).grid(row=3, column=1, sticky="w")
        ttk.Label(status_frame, text="Target:").grid(row=4, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.target_status_var).grid(row=4, column=1, sticky="w")
        ttk.Label(status_frame, text="Mode:").grid(row=5, column=0, sticky="w")
        ttk.Label(status_frame, textvariable=self.mode_summary_var).grid(row=5, column=1, sticky="w")

        notebook = ttk.Notebook(self.controls_frame)
        notebook.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        tracking_tab = ttk.Frame(notebook)
        calib_tab = ttk.Frame(notebook)
        notebook.add(tracking_tab, text="Tracking")
        notebook.add(calib_tab, text="Calibration")

        tracking_tab.columnconfigure(0, weight=1)
        action_frame = ttk.Frame(tracking_tab)
        action_frame.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        action_frame.columnconfigure(0, weight=1)
        action_frame.columnconfigure(1, weight=1)

        self.engage_button = ttk.Button(action_frame, text="Disengage", command=self._toggle_engage)
        self.engage_button.grid(row=0, column=0, sticky="ew", padx=2)
        self.laser_button = ttk.Button(action_frame, text="Laser OFF", command=self._toggle_laser)
        self.laser_button.grid(row=0, column=1, sticky="ew", padx=2)

        target_frame = ttk.LabelFrame(tracking_tab, text="Targeting")
        target_frame.grid(row=1, column=0, sticky="ew", padx=6, pady=6)
        target_frame.columnconfigure(0, weight=1)
        target_frame.columnconfigure(1, weight=1)
        target_frame.columnconfigure(2, weight=1)
        ttk.Radiobutton(target_frame, text="Head", value="HEAD", variable=self.target_mode_var,
                        command=self._on_target_mode_change).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(target_frame, text="Chest", value="CHEST", variable=self.target_mode_var,
                        command=self._on_target_mode_change).grid(row=0, column=1, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(target_frame, text="Hip", value="HIP", variable=self.target_mode_var,
                        command=self._on_target_mode_change).grid(row=0, column=2, sticky="w", padx=4, pady=2)

        chest_row = ttk.Frame(target_frame)
        chest_row.grid(row=1, column=0, columnspan=3, sticky="ew", padx=4, pady=(4, 2))
        chest_row.columnconfigure(1, weight=1)
        ttk.Label(chest_row, text="Chest offset (shoulder → hip)").grid(row=0, column=0, sticky="w")
        self.chest_beta_scale = ttk.Scale(
            chest_row, from_=0.0, to=1.0, variable=self.chest_beta_var, command=self._on_chest_beta_change
        )
        self.chest_beta_scale.grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Label(chest_row, textvariable=self.chest_beta_label_var, width=5).grid(row=0, column=2, sticky="e")

        fire_frame = ttk.LabelFrame(tracking_tab, text="Fire Mode")
        fire_frame.grid(row=2, column=0, sticky="ew", padx=6, pady=6)
        fire_frame.columnconfigure(0, weight=1)
        fire_frame.columnconfigure(1, weight=1)
        ttk.Radiobutton(fire_frame, text="Single", value="single", variable=self.fire_mode_var,
                        command=self._on_fire_mode_change).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(fire_frame, text="Burst", value="burst", variable=self.fire_mode_var,
                        command=self._on_fire_mode_change).grid(row=0, column=1, sticky="w", padx=4, pady=2)
        self.fire_status_label = ttk.Label(fire_frame, text="Standby", foreground="#666666")
        self.fire_status_label.grid(row=1, column=0, columnspan=2, sticky="w", padx=4, pady=(4, 2))
        self.fire_button = ttk.Button(fire_frame, text="Fire", command=self._fire_action, state="disabled")
        self.fire_button.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=(4, 2))

        display_frame = ttk.LabelFrame(tracking_tab, text="Display")
        display_frame.grid(row=3, column=0, sticky="ew", padx=6, pady=6)
        display_frame.columnconfigure(0, weight=1)
        self.skeleton_var = tk.BooleanVar(value=params.get("show_skeleton", True))
        self.crosshair_var = tk.BooleanVar(value=params.get("show_crosshair", True))
        self.target_box_var = tk.BooleanVar(value=params.get("show_target_box", True))
        self.dead_zone_var = tk.BooleanVar(value=params.get("show_dead_zone", True))
        ttk.Checkbutton(display_frame, text="Show skeleton", variable=self.skeleton_var,
                        command=lambda: self.state.update(show_skeleton=self.skeleton_var.get())).grid(
            row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(display_frame, text="Show crosshair", variable=self.crosshair_var,
                        command=lambda: self.state.update(show_crosshair=self.crosshair_var.get())).grid(
            row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(display_frame, text="Show target box", variable=self.target_box_var,
                        command=lambda: self.state.update(show_target_box=self.target_box_var.get())).grid(
            row=2, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(display_frame, text="Show dead zone", variable=self.dead_zone_var,
                        command=lambda: self.state.update(show_dead_zone=self.dead_zone_var.get())).grid(
            row=3, column=0, sticky="w", padx=4, pady=2)

        behaviour_frame = ttk.LabelFrame(tracking_tab, text="Behaviour")
        behaviour_frame.grid(row=4, column=0, sticky="ew", padx=6, pady=6)
        behaviour_frame.columnconfigure(0, weight=1)
        self.mirror_var = tk.BooleanVar(value=params.get("mirror", True))
        self.rotate_var = tk.BooleanVar(value=params.get("rotate_180", True))
        self.invert_pan_var = tk.BooleanVar(value=params.get("invert_pan", False))
        self.invert_tilt_var = tk.BooleanVar(value=params.get("invert_tilt", False))
        ttk.Checkbutton(behaviour_frame, text="Mirror preview", variable=self.mirror_var,
                        command=lambda: self.state.update(mirror=self.mirror_var.get())).grid(
            row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(behaviour_frame, text="Rotate 180 deg", variable=self.rotate_var,
                        command=lambda: self.state.update(rotate_180=self.rotate_var.get())).grid(
            row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(behaviour_frame, text="Invert pan (PC)", variable=self.invert_pan_var,
                        command=lambda: self.state.update(invert_pan=self.invert_pan_var.get())).grid(
            row=2, column=0, sticky="w", padx=4, pady=2)
        ttk.Checkbutton(behaviour_frame, text="Invert tilt (PC)", variable=self.invert_tilt_var,
                        command=lambda: self.state.update(invert_tilt=self.invert_tilt_var.get())).grid(
            row=3, column=0, sticky="w", padx=4, pady=2)

        mode_frame = ttk.LabelFrame(tracking_tab, text="Control Mode")
        mode_frame.grid(row=5, column=0, sticky="ew", padx=6, pady=6)
        self.mode_var = tk.StringVar(value="abs" if params.get("use_absolute", True) else "step")
        ttk.Radiobutton(mode_frame, text="Absolute A/B angles", value="abs", variable=self.mode_var,
                        command=self._on_mode_change).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Radiobutton(mode_frame, text="Step nudges", value="step", variable=self.mode_var,
                        command=self._on_mode_change).grid(row=1, column=0, sticky="w", padx=4, pady=2)

        button_frame = ttk.Frame(tracking_tab)
        button_frame.grid(row=6, column=0, sticky="ew", padx=6, pady=6)
        button_frame.columnconfigure((0, 1, 2), weight=1)
        ttk.Button(button_frame, text="Center servos", command=self._center_servos).grid(
            row=0, column=0, sticky="ew", padx=4, pady=2)
        ttk.Button(button_frame, text="Stop motion", command=self._stop_servos).grid(
            row=0, column=1, sticky="ew", padx=4, pady=2)
        ttk.Button(button_frame, text="Reset smoothing", command=self._reset_filter).grid(
            row=0, column=2, sticky="ew", padx=4, pady=2)
        calib_tab.columnconfigure(1, weight=1)

        ttk.Label(calib_tab, text="Demo distance (m)").grid(row=0, column=0, sticky="w", padx=8, pady=4)
        self.distance_var = tk.DoubleVar(value=params.get("demo_distance_m", 1.37))
        self.distance_label_var = tk.StringVar(value=f"{self.distance_var.get():.2f} m")
        distance_scale = ttk.Scale(calib_tab, from_=0.5, to=6.0, variable=self.distance_var,
                                   command=lambda _: self._on_distance_change())
        distance_scale.grid(row=0, column=1, sticky="ew", padx=8, pady=4)
        ttk.Label(calib_tab, textvariable=self.distance_label_var).grid(row=0, column=2, sticky="w", padx=8)

        ttk.Label(calib_tab, text="HFOV (deg)").grid(row=1, column=0, sticky="w", padx=8, pady=4)
        self.hfov_var = tk.DoubleVar(value=params.get("hfov_deg", 70.0))
        self.hfov_label_var = tk.StringVar(value=f"{self.hfov_var.get():.1f} deg")
        hfov_scale = ttk.Scale(calib_tab, from_=40.0, to=120.0, variable=self.hfov_var,
                               command=lambda _: self._on_hfov_change())
        hfov_scale.grid(row=1, column=1, sticky="ew", padx=8, pady=4)
        ttk.Label(calib_tab, textvariable=self.hfov_label_var).grid(row=1, column=2, sticky="w", padx=8)

        self.vfov_auto_var = tk.BooleanVar(value=params.get("vfov_auto", True))
        ttk.Checkbutton(calib_tab, text="VFOV auto (aspect)", variable=self.vfov_auto_var,
                        command=self._on_vfov_auto_toggle).grid(row=2, column=0, sticky="w", padx=8, pady=4)
        self.vfov_var = tk.DoubleVar(
            value=params.get("vfov_deg", 60.0) if params.get("vfov_deg", 0.0) > 0 else 60.0)
        self.vfov_label_var = tk.StringVar(
            value="auto" if self.vfov_auto_var.get() else f"{self.vfov_var.get():.1f} deg")
        self.vfov_scale = ttk.Scale(calib_tab, from_=20.0, to=120.0, variable=self.vfov_var,
                                    command=lambda _: self._on_vfov_change())
        self.vfov_scale.grid(row=2, column=1, sticky="ew", padx=8, pady=4)
        ttk.Label(calib_tab, textvariable=self.vfov_label_var).grid(row=2, column=2, sticky="w", padx=8)
        self._update_vfov_control_state()

        baseline_frame = ttk.LabelFrame(calib_tab, text="Baseline offsets (m)")
        baseline_frame.grid(row=3, column=0, columnspan=3, sticky="ew", padx=8, pady=6)
        baseline_frame.columnconfigure((1, 2, 3), weight=1)
        self.baseline_vars = {
            "bx": tk.StringVar(value=f"{params.get('baseline_bx', 0.05):.3f}"),
            "by": tk.StringVar(value=f"{params.get('baseline_by', 0.02):.3f}"),
            "bz": tk.StringVar(value=f"{params.get('baseline_bz', 0.07):.3f}"),
        }
        ttk.Label(baseline_frame, text="bx").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(baseline_frame, textvariable=self.baseline_vars["bx"], width=8).grid(
            row=0, column=1, sticky="ew", padx=4, pady=2)
        ttk.Label(baseline_frame, text="by").grid(row=0, column=2, sticky="w", padx=4, pady=2)
        ttk.Entry(baseline_frame, textvariable=self.baseline_vars["by"], width=8).grid(
            row=0, column=3, sticky="ew", padx=4, pady=2)
        ttk.Label(baseline_frame, text="bz").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        ttk.Entry(baseline_frame, textvariable=self.baseline_vars["bz"], width=8).grid(
            row=1, column=1, sticky="ew", padx=4, pady=2)
        ttk.Button(baseline_frame, text="Apply baseline", command=self._apply_baseline).grid(
            row=1, column=3, sticky="e", padx=4, pady=2)

        crosshair_frame = ttk.LabelFrame(calib_tab, text="Crosshair")
        crosshair_frame.grid(row=4, column=0, columnspan=3, sticky="ew", padx=8, pady=6)
        crosshair_frame.columnconfigure((1, 2), weight=1)
        self.crosshair_auto_var = tk.BooleanVar(value=params.get("crosshair_auto", True))
        ttk.Checkbutton(crosshair_frame, text="Auto size", variable=self.crosshair_auto_var,
                        command=self._on_crosshair_auto_toggle).grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.crosshair_size_var = tk.IntVar(value=int(params.get("crosshair_size", 36)))
        self.crosshair_gap_var = tk.IntVar(value=int(params.get("crosshair_gap", 12)))
        self.crosshair_size_spin = tk.Spinbox(
            crosshair_frame, from_=6, to=200, textvariable=self.crosshair_size_var, width=6,
            command=self._apply_crosshair)
        self.crosshair_size_spin.grid(row=0, column=1, sticky="ew", padx=4, pady=2)
        self.crosshair_size_spin.bind("<Return>", lambda _: self._apply_crosshair())
        self.crosshair_size_spin.bind("<FocusOut>", lambda _: self._apply_crosshair())
        self.crosshair_gap_spin = tk.Spinbox(
            crosshair_frame, from_=2, to=200, textvariable=self.crosshair_gap_var, width=6,
            command=self._apply_crosshair)
        self.crosshair_gap_spin.grid(row=0, column=2, sticky="ew", padx=4, pady=2)
        self.crosshair_gap_spin.bind("<Return>", lambda _: self._apply_crosshair())
        self.crosshair_gap_spin.bind("<FocusOut>", lambda _: self._apply_crosshair())
        self._update_crosshair_controls()

        ttk.Label(calib_tab, text="Dead-zone ratio").grid(row=5, column=0, sticky="w", padx=8, pady=4)
        self.dead_zone_ratio_var = tk.DoubleVar(value=params.get("dead_zone_ratio", 0.12))
        self.dead_zone_ratio_label = tk.StringVar(value=f"{self.dead_zone_ratio_var.get():.2f}")
        ttk.Scale(calib_tab, from_=0.05, to=0.3, variable=self.dead_zone_ratio_var,
                  command=lambda _: self._on_dead_zone_change()).grid(row=5, column=1, sticky="ew", padx=8, pady=4)
        ttk.Label(calib_tab, textvariable=self.dead_zone_ratio_label).grid(row=5, column=2, sticky="w", padx=8)

        log_frame = ttk.LabelFrame(self.controls_frame, text="Log")
        log_frame.grid(row=2, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=10, wrap="word", state="disabled")
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, sticky="ns")

        ttk.Button(self.controls_frame, text="Quit", command=self.on_close).grid(
            row=3, column=0, sticky="e", pady=(8, 0))

        self._update_chest_controls()

        if not PIL_AVAILABLE:
            self._append_log("[UI] Pillow not available; install pillow for faster video rendering.")
        if not PLAYSOUND_AVAILABLE:
            self._append_log("[UI] playsound not available; install with 'pip install playsound==1.3.0' for fire sounds.")

        self._update_engage_button_text()
        self._update_laser_button_text(self.laser_active.get())

    def _update_column_weights(self) -> None:
        if self.controls_visible:
            self.columnconfigure(0, weight=80)
            self.columnconfigure(1, weight=20)
        else:
            self.columnconfigure(0, weight=100)
            self.columnconfigure(1, weight=0)

    def _on_mousewheel(self, event) -> None:
        if getattr(self, "controls_canvas", None) is not None:
            delta = event.delta
            if delta == 0:
                return
            self.controls_canvas.yview_scroll(int(-delta / 120), "units")

    def _poll_queues(self) -> None:
        self._drain_telemetry()
        self._drain_logs()
        self.after(100, self._poll_queues)

    def _update_video(self) -> None:
        frame = None
        updated = False
        try:
            while True:
                frame = self.frame_queue.get_nowait()
                updated = True
        except queue.Empty:
            pass
        if updated:
            if frame is None:
                self.video_label.configure(text="Video stopped", image="")
                self._video_image = None
            else:
                photo = self._frame_to_photo(frame)
                if photo is not None:
                    self._video_image = photo
                    self.video_label.configure(image=self._video_image, text="")
        self.after(30, self._update_video)

    def _frame_to_photo(self, frame: Any) -> Optional[tk.PhotoImage]:
        if PIL_AVAILABLE and Image is not None and ImageTk is not None:
            image = Image.fromarray(frame)
            return ImageTk.PhotoImage(image=image)
        ret, buf = cv2.imencode('.png', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if not ret:
            return None
        data = base64.b64encode(buf).decode('ascii')
        return tk.PhotoImage(data=data)
    def _drain_telemetry(self) -> None:
        updated = False
        while True:
            try:
                data = self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
            self.fps_var.set(f"{data.get('fps', 0.0):.1f}")
            self.pan_var.set(f"{data.get('pan', SERVO_CENTER):.1f}")
            self.tilt_var.set(f"{data.get('tilt', SERVO_CENTER):.1f}")

            target_locked = data.get("target_locked", False)
            self._safe_person_present = bool(data.get("safe_person_present", False))
            self._current_target_locked = target_locked
            self._update_fire_status_label(target_locked)

            auto_tracking = bool(data.get("auto_tracking", self.engaged_var.get()))
            if self.engaged_var.get() != auto_tracking:
                self.engaged_var.set(auto_tracking)
            self._update_engage_button_text()

            use_abs = bool(data.get("use_absolute", self.mode_var.get() == "abs"))
            self.mode_var.set("abs" if use_abs else "step")

            laser_on = bool(data.get("laser_on", self.laser_active.get()))
            if self.laser_active.get() != laser_on:
                self.laser_active.set(laser_on)
            self._update_laser_button_text(laser_on)

            target_mode_data = data.get("target_mode")
            if target_mode_data:
                mode_upper = str(target_mode_data).upper()
                if self.target_mode_var.get().upper() != mode_upper:
                    self._updating_target_mode = True
                    self.target_mode_var.set(mode_upper)
                    self._updating_target_mode = False
                    self._update_chest_controls()

            if "chest_beta" in data and data["chest_beta"] is not None:
                try:
                    beta_val = float(data["chest_beta"])
                except (TypeError, ValueError):
                    beta_val = self.chest_beta_var.get()
                if abs(self.chest_beta_var.get() - beta_val) > 1e-4:
                    self._updating_chest_beta = True
                    self.chest_beta_var.set(beta_val)
                    self._updating_chest_beta = False
                self._update_chest_beta_label()

            if data.get("servo_connected", False):
                status = "Connected" if not data.get("simulation", False) else "Simulation"
            else:
                status = "Disconnected"
            self.servo_status_var.set(status)
            if self._safe_person_present:
                self.target_status_var.set("SAFE HOLD")
            else:
                self.target_status_var.set("TRACKING" if target_locked else "SEARCHING")
            updated = True
        if updated:
            self._update_mode_summary()

    def _drain_logs(self) -> None:
        while True:
            try:
                message = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(message)

    def _append_log(self, message: str) -> None:
        self.log_text.config(state="normal")
        self.log_text.insert("end", message + "\n")
        line_count = int(self.log_text.index("end-1c").split('.')[0])
        if line_count > 500:
            self.log_text.delete("1.0", "2.0")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _update_fire_status_label(self, target_locked: bool) -> None:
        if self._safe_person_present:
            text = "SAFE PERSON - HOLD"
            color = "#1976d2"
        elif target_locked:
            mode = self.fire_mode_var.get()
            color = "#f57c00" if mode == "single" else "#ff1744"
            text = f"Target Locked ({mode.title()})"
        else:
            color = "#666666"
            text = "Standby"
        self.fire_status_label.configure(text=text, foreground=color)
        self._refresh_fire_button_state()

    def _refresh_fire_button_state(self) -> None:
        if self.engaged_var.get() and self._current_target_locked and not self._safe_person_present:
            self.fire_button.configure(state="normal")
        else:
            self.fire_button.configure(state="disabled")

    def _update_chest_beta_label(self) -> None:
        self.chest_beta_label_var.set(f"{self.chest_beta_var.get():.2f}")

    def _update_chest_controls(self) -> None:
        if getattr(self, "chest_beta_scale", None) is None:
            return
        if self.target_mode_var.get().upper() == "CHEST":
            self.chest_beta_scale.state(["!disabled"])
        else:
            self.chest_beta_scale.state(["disabled"])
        self._update_chest_beta_label()

    def _on_target_mode_change(self) -> None:
        mode = self.target_mode_var.get().upper()
        if getattr(self, "_updating_target_mode", False):
            self._update_chest_controls()
            return
        self.state.update(target_mode=mode)
        self._update_chest_controls()

    def _on_chest_beta_change(self, value=None) -> None:
        try:
            beta = float(value) if value is not None else float(self.chest_beta_var.get())
        except (TypeError, ValueError):
            beta = float(self.chest_beta_var.get())
        beta = max(0.0, min(1.0, beta))
        if abs(self.chest_beta_var.get() - beta) > 1e-4:
            self.chest_beta_var.set(beta)
        self._update_chest_beta_label()
        if getattr(self, "_updating_chest_beta", False):
            return
        self.state.update(chest_beta=beta)

    def _toggle_controls(self) -> None:
        if self.controls_visible:
            self.right_column.grid_remove()
            self.controls_visible = False
            self.toggle_controls_btn.configure(text="Show Controls")
        else:
            self.right_column.grid(row=1, column=1, sticky="nsew", padx=10, pady=10)
            self.controls_visible = True
            self.toggle_controls_btn.configure(text="Hide Controls")
        self._update_column_weights()
    def _toggle_engage(self) -> None:
        new_state = not self.engaged_var.get()
        self.engaged_var.set(new_state)
        self.state.update(auto_tracking=new_state)
        self._update_engage_button_text()
        self._refresh_fire_button_state()

    def _update_engage_button_text(self) -> None:
        if self.engaged_var.get():
            self.engage_button.configure(text="Disengage")
        else:
            self.engage_button.configure(text="Engage")

    def _toggle_laser(self) -> None:
        new_state = not self.laser_active.get()
        self.laser_active.set(new_state)
        self.state.update(laser_requested=new_state)
        self._update_laser_button_text(new_state)

    def _update_laser_button_text(self, active: bool) -> None:
        self.laser_button.configure(text="Laser ON" if active else "Laser OFF")

    def _on_fire_mode_change(self) -> None:
        mode = self.fire_mode_var.get()
        self.state.update(fire_mode=mode)
        self._update_fire_status_label(self._current_target_locked)

    def _fire_action(self) -> None:
        if not self.engaged_var.get():
            self._append_log("[UI] Fire ignored: system disengaged.")
            return
        if not self._current_target_locked:
            self._append_log("[UI] Fire ignored: no target locked.")
            return
        self._play_fire_sound(self.fire_mode_var.get())

    def _play_fire_sound(self, mode: str) -> None:
        if not PLAYSOUND_AVAILABLE or playsound is None:
            if not self._sound_warning_sent:
                self._append_log("[UI] Install playsound to enable fire sounds: pip install playsound==1.3.0")
                self._sound_warning_sent = True
            return
        sound_path = SINGLE_FIRE_SOUND if mode == "single" else BURST_FIRE_SOUND
        path = Path(sound_path)
        if not path.exists():
            self._append_log(f"[UI] Sound file not found: {path}")
            return

        def runner() -> None:
            try:
                playsound(str(path))
            except Exception as exc:
                self._append_log(f"[UI] Sound playback error: {exc}")

        threading.Thread(target=runner, daemon=True).start()

    def _on_mode_change(self) -> None:
        use_abs = self.mode_var.get() == "abs"
        self.state.update(use_absolute=use_abs)
        self._update_mode_summary()

    def _update_mode_summary(self) -> None:
        self.mode_summary_var.set("ABS (A/B angles)" if self.mode_var.get() == "abs" else "STEP nudge mode")
    def _center_servos(self) -> None:
        self.command_queue.put(("center", None))

    def _stop_servos(self) -> None:
        self.command_queue.put(("stop", None))

    def _reset_filter(self) -> None:
        self.command_queue.put(("recenter_filter", None))

    def _on_distance_change(self) -> None:
        value = float(self.distance_var.get())
        self.distance_label_var.set(f"{value:.2f} m")
        self.state.update(demo_distance_m=value)

    def _on_hfov_change(self) -> None:
        value = float(self.hfov_var.get())
        self.hfov_label_var.set(f"{value:.1f} deg")
        self.state.update(hfov_deg=value)

    def _on_vfov_auto_toggle(self) -> None:
        auto = self.vfov_auto_var.get()
        self.state.update(vfov_auto=auto)
        if auto:
            self.vfov_label_var.set("auto")
        else:
            self._on_vfov_change()
        self._update_vfov_control_state()

    def _update_vfov_control_state(self) -> None:
        if self.vfov_auto_var.get():
            self.vfov_scale.state(["disabled"])
        else:
            self.vfov_scale.state(["!disabled"])

    def _on_vfov_change(self) -> None:
        if self.vfov_auto_var.get():
            return
        value = float(self.vfov_var.get())
        self.vfov_label_var.set(f"{value:.1f} deg")
        self.state.update(vfov_deg=value)
    def _apply_baseline(self) -> None:
        try:
            bx = float(self.baseline_vars["bx"].get())
            by = float(self.baseline_vars["by"].get())
            bz = float(self.baseline_vars["bz"].get())
        except ValueError:
            self._append_log("[UI] Baseline values must be numeric.")
            return
        self.state.update(baseline_bx=bx, baseline_by=by, baseline_bz=bz)
        self._append_log(f"[UI] Baseline set to bx={bx:.3f}, by={by:.3f}, bz={bz:.3f}")

    def _on_crosshair_auto_toggle(self) -> None:
        auto = self.crosshair_auto_var.get()
        self.state.update(crosshair_auto=auto)
        self._update_crosshair_controls()
        if not auto:
            self._apply_crosshair()

    def _update_crosshair_controls(self) -> None:
        state = "disabled" if self.crosshair_auto_var.get() else "normal"
        self.crosshair_size_spin.configure(state=state)
        self.crosshair_gap_spin.configure(state=state)

    def _apply_crosshair(self) -> None:
        if self.crosshair_auto_var.get():
            return
        size = max(6, int(self.crosshair_size_var.get()))
        gap = max(2, int(self.crosshair_gap_var.get()))
        self.crosshair_size_var.set(size)
        self.crosshair_gap_var.set(gap)
        self.state.update(crosshair_size=size, crosshair_gap=gap)

    def _on_dead_zone_change(self) -> None:
        value = float(self.dead_zone_ratio_var.get())
        self.dead_zone_ratio_label.set(f"{value:.2f}")
        self.state.update(dead_zone_ratio=value)

    def on_close(self) -> None:
        self.state.stop()
        self.command_queue.put(("quit", None))
        self.after(100, self._shutdown_poll)

    def _shutdown_poll(self) -> None:
        if self.worker.is_alive():
            self.after(100, self._shutdown_poll)
            return
        try:
            self.servo.set_laser(False)
        except Exception:
            pass
        try:
            self.servo.center()
        except Exception:
            pass
        self.servo.close()
        self.destroy()

def main() -> None:
    state = SharedState()
    servo = ServoInterface()
    telemetry_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=10)
    log_queue: "queue.Queue[str]" = queue.Queue(maxsize=200)
    command_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
    frame_queue: "queue.Queue[Optional[Any]]" = queue.Queue(maxsize=3)

    worker = TrackingWorker(state, servo, telemetry_queue, log_queue, command_queue, frame_queue)
    worker.start()

    app = ControlPanel(state, servo, worker, telemetry_queue, log_queue, command_queue, frame_queue)
    try:
        app.mainloop()
    finally:
        state.stop()
        command_queue.put(("quit", None))
        worker.join(timeout=3.0)
        try:
            servo.set_laser(False)
        except Exception:
            pass
        try:
            if servo.serial or servo.simulation:
                servo.center()
        except Exception:
            pass
        servo.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
