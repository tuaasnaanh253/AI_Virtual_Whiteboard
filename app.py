import os
import sys
import time
import logging
import urllib.request
import traceback
import threading
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict, Any

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("vboard")

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

ColorTuple = Tuple[int, int, int]
PaletteType = List[Tuple[str, ColorTuple]]
Point2D = Tuple[int, int]

# Resolution configurations
WINDOW_W: int = 960
WINDOW_H: int = 540
DETECT_W: int = 320
TARGET_FPS: int = 30

# Smoothing & Blending factors
SMOOTH_FACTOR: float = 0.38 
CAM_CONTRAST: float = 0.85      
CAM_BRIGHTNESS: int = -5        
BLEND_FRAME_WEIGHT: float = 0.25
BLEND_CANVAS_WEIGHT: float = 0.85

# Gesture ratios
FINGER_EXT_RATIO: float = 0.58

# Beautiful Harmonic Palette
PALETTE: PaletteType = [
    ("green", (0, 200, 80)),
    ("blue", (245, 130, 0)),
    ("pink", (200, 0, 160)),
    ("orange", (0, 100, 240)),
    ("white", (225, 225, 225)),
]

BASE_DIR: Path = Path(__file__).resolve().parent
MODEL_PATH: Path = BASE_DIR / "hand_landmarker.task"
MODEL_URL: str = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
WINDOW_NAME: str = "Virtual Whiteboard"

@dataclass
class HandState:
    mode: str
    hand_id: int
    idx_up: bool
    mid_up: bool

def get_empty_state() -> HandState:
    return HandState(mode="IDLE", hand_id=0, idx_up=False, mid_up=False)

class WhiteboardState:
    def __init__(self, w: int, h: int) -> None:
        self.canvas: np.ndarray = np.zeros((h, w, 3), dtype=np.uint8)
        self.brush_size: int = 8
        self.eraser_size: int = 40
        self.color_idx: int = 0
        
        # Tools & confirmation configurations
        self.active_tool: str = "brush"  # "brush" or "eraser"
        self.hover_button_idx: int = -1
        self.dwell_frames: int = 0
        self.dwell_threshold: int = 30   # ~1.0 second dwell at 30 FPS

        # Tolerance buffers for smooth unbroken lines
        self.lost_frames: int = 0

        self.prev_point: Optional[np.ndarray] = None
        self.current: HandState = get_empty_state()

        # Alert Toast notifications
        self.toast_message: str = ""
        self.toast_expiry: float = 0.0

    def set_toast(self, message: str, duration: float = 1.2):
        self.toast_message = message
        self.toast_expiry = time.time() + duration

    def clear(self) -> None:
        self.canvas[:] = 0
        self.set_toast("Whiteboard Cleared!", 1.5)
        logger.info("Canvas wiped clean.")

    def get_color(self) -> ColorTuple:
        if self.active_tool == "eraser":
            return (0, 0, 0)
        return PALETTE[self.color_idx][1]

def ensure_model(model_url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 1024: 
        return
    logger.info(f"Downloading hand landmarker model...")
    try:
        urllib.request.urlretrieve(model_url, output_path)
    except Exception as e:
        logger.error(f"Error with downloading model: {e}")
        sys.exit(1)

def create_detector(model_path: Path) -> vision.HandLandmarker:
    base = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base, 
        running_mode=vision.RunningMode.VIDEO, 
        num_hands=1,
        min_hand_detection_confidence=0.55, 
        min_hand_presence_confidence=0.50, 
        min_tracking_confidence=0.50,
    )
    return vision.HandLandmarker.create_from_options(options)

class ThreadedCamera:
    def __init__(self, src: Any, width: int, height: int, fps: int):
        self.cap = cv2.VideoCapture(src)
        if isinstance(src, int):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")) 
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        else:
            # Force buffer size to 1 to completely eliminate lag on IP Camera streams
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.grabbed, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()

    def start(self):
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while self.started:
            grabbed, frame = self.cap.read()
            if grabbed:
                with self.read_lock:
                    self.grabbed = grabbed
                    self.frame = frame
            time.sleep(0.005)  # Slight sleep to yield CPU execution

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.read_lock:
            frame = self.frame.copy() if self.frame is not None else None
            grabbed = self.grabbed
        return grabbed, frame

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def release(self):
        self.started = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=0.5)
        self.cap.release()

def open_camera(cam_source: Any, width: int, height: int, fps: int) -> Tuple[Any, int, int]:
    """Gracefully opens the camera source and returns a lag-free ThreadedCamera."""
    logger.info(f"Connecting to camera source: {cam_source}...")
    
    try:
        t_cam = ThreadedCamera(cam_source, width, height, fps)
        if not t_cam.grabbed:
            raise RuntimeError("Initial frame capture failed.")
        t_cam.start()
    except Exception as e:
        logger.warning(f"Failed to connect to source: {cam_source} ({e}). Falling back to local default webcam 0...")
        
        try:
            t_cam = ThreadedCamera(0, width, height, fps)
            if not t_cam.grabbed:
                raise RuntimeError("Webcam 0 initial capture failed.")
            t_cam.start()
        except Exception as e2:
            logger.warning("Local webcam 0 failed. Trying local webcam 1...")
            t_cam = ThreadedCamera(1, width, height, fps)
            if not t_cam.grabbed:
                raise RuntimeError("No responsive camera source (IP or built-in webcam) found.")
            t_cam.start()
        
    _, first_frame = t_cam.read()
    real_h, real_w = first_frame.shape[:2]
    logger.info(f"Camera successfully connected via Background Threading. Resolution: {real_w}x{real_h}")
    return t_cam, real_h, real_w

def get_distance(a: Point2D, b: Point2D) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

def smooth_cursor(prev: Optional[np.ndarray], target: Point2D, smooth_factor: float) -> np.ndarray:
    if prev is None:
        return np.array(target, dtype=np.float32) 
    return prev * (1.0 - smooth_factor) + np.array(target, dtype=np.float32) * smooth_factor

def extract_pixel_coords(hand_landmarks: Any, width: int, height: int) -> List[Point2D]:
    points: List[Point2D] = []
    for lm in hand_landmarks:
        x = int(np.clip(lm.x * width, 0, width - 1))
        y = int(np.clip(lm.y * height, 0, height - 1))
        points.append((x, y))
    return points

def save_canvas(canvas: np.ndarray, base_dir: Path, state: WhiteboardState) -> None:
    out_dir = base_dir / "captures"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"whiteboard_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(path), canvas)
    state.set_toast("Screenshot Saved!", 1.5)
    logger.info(f"Screenshot saved: {path.name}")

def classify_gesture(points: List[Point2D]) -> HandState:
    """Classifies fingers using adaptive sizes to remain robust at any camera distance."""
    palm_size = max(get_distance(points[0], points[9]), get_distance(points[5], points[17]), 1.0)
    
    # Adaptive vertical gap threshold (scaled to hand distance from lens)
    adaptive_gap = palm_size * 0.12
    
    idx_up: bool = points[8][1] < points[6][1] - adaptive_gap
    mid_up: bool = points[12][1] < points[10][1] - adaptive_gap
    
    idx_ext: bool = get_distance(points[8], points[5]) > palm_size * FINGER_EXT_RATIO

    if idx_up and mid_up: 
        mode = "SELECTION"
    elif idx_up or idx_ext: 
        mode = "DRAWING"
    else: 
        mode = "IDLE"

    return HandState(mode=mode, hand_id=1, idx_up=idx_up, mid_up=mid_up)

def process_frame(frame: np.ndarray, detector: vision.HandLandmarker, detect_w: int, win_w: int, win_h: int) -> Any:
    flipped = cv2.flip(frame, 1)
    small = cv2.resize(flipped, (detect_w, int(win_h * detect_w / win_w)))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_image, int(time.monotonic() * 1000))
    return result.hand_landmarks[0] if result.hand_landmarks else None

def update_state(state: WhiteboardState, hand_landmarks: Any, win_w: int, win_h: int, menu_height: int, item_width: int) -> None:
    points = extract_pixel_coords(hand_landmarks, win_w, win_h)
    state.current = classify_gesture(points)
    
    cursor = smooth_cursor(state.prev_point, points[8], SMOOTH_FACTOR)
    cx, cy = int(cursor[0]), int(cursor[1])

    # 1. SELECTION & QUICK-ERASING (2 extended fingers)
    if state.current.mode == "SELECTION":
        if cy < menu_height:
            # A. Inside Top Menu: Act as visual cursor selection
            state.prev_point = None
            col = cx // item_width
            if 0 <= col < 7:
                state.hover_button_idx = col
                if col < 5:
                    if state.color_idx != col or state.active_tool != "brush":
                        state.color_idx = col
                        state.active_tool = "brush"
                        state.set_toast(f"Color: {PALETTE[col][0].upper()}")
                    state.dwell_frames = 0
                elif col == 5:
                    if state.active_tool != "eraser":
                        state.active_tool = "eraser"
                        state.set_toast("Tool: ERASER")
                    state.dwell_frames = 0
                elif col == 6:
                    state.dwell_frames += 1
                    if state.dwell_frames >= state.dwell_threshold:
                        state.clear()
                        state.dwell_frames = 0
            else:
                state.hover_button_idx = -1
                state.dwell_frames = 0
        else:
            # B. Inside Canvas: Act immediately as a two-finger ERASER!
            state.hover_button_idx = -1
            state.dwell_frames = 0
            
            if state.prev_point is not None:
                p1 = tuple(state.prev_point.astype(int))
                p2 = (cx, cy)
                
                # Double-composite line + circle to ensure no gaps when erasing fast
                cv2.circle(state.canvas, p2, state.eraser_size, (0, 0, 0), -1, lineType=cv2.LINE_AA)
                cv2.line(state.canvas, p1, p2, (0, 0, 0), state.eraser_size * 2, lineType=cv2.LINE_AA)
            else:
                cv2.circle(state.canvas, (cx, cy), state.eraser_size, (0, 0, 0), -1, lineType=cv2.LINE_AA)
                
            state.prev_point = cursor

    # 2. DRAWING MODE (Index finger extended only)
    elif state.current.mode == "DRAWING":
        state.hover_button_idx = -1
        state.dwell_frames = 0
        
        # Lock drawing coordinates below menu height to keep toolbar clean
        if cy > menu_height:
            if state.prev_point is not None:
                p1 = tuple(state.prev_point.astype(int))
                p2 = (cx, cy)
                
                if state.active_tool == "eraser":
                    cv2.circle(state.canvas, p2, state.eraser_size, (0, 0, 0), -1, lineType=cv2.LINE_AA)
                    cv2.line(state.canvas, p1, p2, (0, 0, 0), state.eraser_size * 2, lineType=cv2.LINE_AA)
                else:
                    cv2.line(state.canvas, p1, p2, state.get_color(), state.brush_size, lineType=cv2.LINE_AA)
            else:
                # First frame: Draw a single solid circle so tap gestures work
                if state.active_tool == "eraser":
                    cv2.circle(state.canvas, (cx, cy), state.eraser_size, (0, 0, 0), -1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(state.canvas, (cx, cy), state.brush_size // 2, state.get_color(), -1, lineType=cv2.LINE_AA)
                    
            state.prev_point = cursor
        else:
            state.prev_point = None
            
    else:  # IDLE
        state.prev_point = None
        state.hover_button_idx = -1
        state.dwell_frames = 0

def compose_image(frame: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    mask = cv2.threshold(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), 1, 255, cv2.THRESH_BINARY)[1]
    base = cv2.convertScaleAbs(frame, alpha=CAM_CONTRAST, beta=CAM_BRIGHTNESS)
    out = base.copy()
    out[mask > 0] = cv2.addWeighted(base, BLEND_FRAME_WEIGHT, canvas, BLEND_CANVAS_WEIGHT, 0)[mask > 0]
    return out

def draw_hud(frame: np.ndarray, state: WhiteboardState, fps: float, menu_height: int, item_width: int) -> None:
    # 1. Glassmorphism Top Toolbar Overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (WINDOW_W, menu_height), (18, 18, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Render Buttons
    labels = ["GREEN", "BLUE", "PINK", "ORANGE", "WHITE", "ERASER", "CLEAR ALL"]
    for i in range(7):
        x1 = i * item_width
        x2 = (i + 1) * item_width
        
        # Margins for a floating button card style
        bx1, by1 = x1 + 8, 10
        bx2, by2 = x2 - 8, menu_height - 10
        
        # Render color items (0 - 4)
        if i < 5:
            color_val = PALETTE[i][1]
            is_active = (state.active_tool == "brush" and state.color_idx == i)
            
            # Glowing outline if active
            if is_active:
                cv2.rectangle(frame, (bx1 - 3, by1 - 3), (bx2 + 3, by2 + 3), (255, 255, 255), 2, cv2.LINE_AA)
                
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color_val, cv2.FILLED)
            
            # Dynamic centered label text
            text_color = (0, 0, 0) if i == 4 else (255, 255, 255)
            draw_centered_text(frame, labels[i], (bx1, by1, bx2, by2), 0.45, text_color, 2)
            
        # Render Eraser item (5)
        elif i == 5:
            is_active = (state.active_tool == "eraser")
            bg_color = (245, 215, 245) if is_active else (210, 180, 210)
            border_color = (255, 255, 255) if is_active else (150, 100, 150)
            
            if is_active:
                cv2.rectangle(frame, (bx1 - 3, by1 - 3), (bx2 + 3, by2 + 3), (0, 225, 255), 2, cv2.LINE_AA)
            
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), bg_color, cv2.FILLED)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), border_color, 1, cv2.LINE_AA)
            draw_centered_text(frame, labels[i], (bx1, by1, bx2, by2), 0.45, (80, 20, 80), 2)
            
        # Render Clear Screen item (6)
        elif i == 6:
            bg_color = (35, 35, 40)
            text_color = (180, 180, 180)
            
            # Hover charging bar confirmation
            if state.hover_button_idx == 6:
                pct = min(state.dwell_frames / state.dwell_threshold, 1.0)
                fill_x = int(bx1 + (bx2 - bx1) * pct)
                cv2.rectangle(frame, (bx1, by1), (fill_x, by2), (0, 0, 180), cv2.FILLED)
                bg_color = (10, 10, 15)
                text_color = (255, 255, 255)
                
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), bg_color, 1 if state.hover_button_idx != 6 else cv2.FILLED, cv2.LINE_AA)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (180, 50, 50), 1, cv2.LINE_AA)
            draw_centered_text(frame, labels[i], (bx1, by1, bx2, by2), 0.45, text_color, 2)

    # 2. Sleek Bottom Status HUD Display
    cv2.rectangle(frame, (15, WINDOW_H - 45), (340, WINDOW_H - 12), (15, 15, 18), cv2.FILLED)
    cv2.rectangle(frame, (15, WINDOW_H - 45), (340, WINDOW_H - 12), (40, 40, 45), 1, cv2.LINE_AA)
    
    current_mode_label = f"Mode: {state.current.mode}"
    if state.current.mode == "IDLE":
        current_mode_label = "Mode: STANDBY"
    elif state.current.mode == "SELECTION" and state.prev_point is not None:
        current_mode_label = "Mode: QUICK ERASER"
    
    tool_label = f"Ink: {PALETTE[state.color_idx][0].upper()} ({state.brush_size}px)"
    if state.active_tool == "eraser" or state.prev_point is not None:
        if state.current.mode == "SELECTION" and state.prev_point is not None:
            tool_label = f"Quick Erasing ({state.eraser_size}px)"
        else:
            tool_label = f"Tool: ERASER ({state.eraser_size}px)"
        
    cv2.putText(frame, f"{current_mode_label}  |  FPS: {fps:.1f}", (28, WINDOW_H - 28), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, tool_label, (28, WINDOW_H - 18), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1, cv2.LINE_AA)

    # 3. Toast Notifications Overlay
    if time.time() < state.toast_expiry:
        tw, th = 260, 36
        tx, ty = (WINDOW_W - tw) // 2, WINDOW_H - 60
        
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (25, 120, 45), cv2.FILLED)
        cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (255, 255, 255), 1, cv2.LINE_AA)
        draw_centered_text(frame, state.toast_message, (tx, ty, tx + tw, ty + th), 0.45, (255, 255, 255), 1)

def draw_centered_text(img, text, bbox, font_scale=0.5, color=(255, 255, 255), thickness=1):
    x1, y1, x2, y2 = bbox
    font = cv2.FONT_HERSHEY_DUPLEX
    (w_text, h_text), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    cx = x1 + (x2 - x1) // 2 - w_text // 2
    cy = y1 + (y2 - y1) // 2 + h_text // 2
    cv2.putText(img, text, (cx, cy), font, font_scale, color, thickness, cv2.LINE_AA)

def handle_key(key: int, state: WhiteboardState) -> bool:
    if key in (27, ord("q")): 
        return False
    if key == 255: 
        return True

    if key == ord("c"):
        state.clear()
    elif key == ord("s"):
        save_canvas(state.canvas, BASE_DIR, state)
    elif key == ord("["):
        if state.active_tool == "eraser":
            state.eraser_size = max(10, state.eraser_size - 4)
            state.set_toast(f"Eraser Size: {state.eraser_size}px")
        else:
            state.brush_size = max(2, state.brush_size - 2)
            state.set_toast(f"Brush Size: {state.brush_size}px")
    elif key == ord("]"):
        if state.active_tool == "eraser":
            state.eraser_size = min(100, state.eraser_size + 4)
            state.set_toast(f"Eraser Size: {state.eraser_size}px")
        else:
            state.brush_size = min(50, state.brush_size + 2)
            state.set_toast(f"Brush Size: {state.brush_size}px")
    elif ord("1") <= key <= ord("5"):
        state.color_idx = key - ord("1")
        state.active_tool = "brush"
        state.set_toast(f"Color: {PALETTE[state.color_idx][0].upper()}")

    return True

def main() -> None:
    ensure_model(MODEL_URL, MODEL_PATH)
    detector = create_detector(MODEL_PATH)
    
    # Primary camera source set to user's IP Camera, with automatic built-in webcam failover
    cam_source = "http://192.168.1.101:8080/video"
    cap, real_h, real_w = open_camera(cam_source, WINDOW_W, WINDOW_H, TARGET_FPS)
    
    state = WhiteboardState(WINDOW_W, WINDOW_H)
    last_time = time.monotonic()

    # Dynamic Menu Toolbar Math
    menu_height = 80
    num_items = 7
    item_width = WINDOW_W // num_items

    logger.info("Main drawing loop active. Standard 1 finger to draw, 2 fingers to hover.")
    state.set_toast("Welcome! Raise Hand to start", 2.0)
    
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok: 
                logger.error("Lost webcam stream connection.")
                break
            
            frame = cv2.resize(frame, (WINDOW_W, WINDOW_H))
            hands = process_frame(frame, detector, DETECT_W, WINDOW_W, WINDOW_H)
            
            if hands:
                state.lost_frames = 0
                update_state(state, hands, WINDOW_W, WINDOW_H, menu_height, item_width)
            else:
                state.lost_frames += 1
                # Missed-frame filter: only break line drawing connection after 3 straight missed detections
                if state.lost_frames > 3:
                    state.prev_point = None
                    state.current.mode = "IDLE"
                state.hover_button_idx = -1
                state.dwell_frames = 0

            # Mirrored Background Frame
            out = cv2.flip(frame, 1)
            
            # Interactive Cursor Feedback
            if hands:
                points = extract_pixel_coords(hands, WINDOW_W, WINDOW_H)
                cursor = smooth_cursor(state.prev_point, points[8], SMOOTH_FACTOR)
                cx, cy = int(cursor[0]), int(cursor[1])
                
                # Active Selection Cursor Feedback (Index + Middle UP)
                if state.current.mode == "SELECTION":
                    if cy < menu_height:
                        # Inside toolbar: Selection Cursor dot
                        cv2.circle(out, (cx, cy), 8, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
                        cv2.circle(out, (cx, cy), 16, (0, 240, 255), 2, cv2.LINE_AA)
                    else:
                        # Inside canvas: 2-finger Quick Eraser preview circle
                        cv2.circle(out, (cx, cy), state.eraser_size, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.circle(out, (cx, cy), 5, (0, 245, 255), cv2.FILLED, cv2.LINE_AA)
                    
                # Active Drawing Brush Feedback (Index UP ONLY)
                elif state.current.mode == "DRAWING" and cy > menu_height:
                    if state.active_tool == "eraser":
                        # Render preview ring of eraser size
                        cv2.circle(out, (cx, cy), state.eraser_size, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.circle(out, (cx, cy), 4, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)
                    else:
                        # Render preview dot of active brush color
                        cv2.circle(out, (cx, cy), state.brush_size // 2 + 3, state.get_color(), cv2.FILLED, cv2.LINE_AA)
                        cv2.circle(out, (cx, cy), state.brush_size // 2 + 5, (255, 255, 255), 1, cv2.LINE_AA)

            # Composite the Digital Canvas Drawings onto background frame
            out = compose_image(out, state.canvas)
            
            # Speed FPS Calculations
            now = time.monotonic()
            fps = 1.0 / (now - last_time)
            last_time = now
            
            # Draw Glassmorphic top bar, buttons, toast alerts and bottom status
            draw_hud(out, state, fps, menu_height, item_width)
            
            cv2.imshow(WINDOW_NAME, out)
            key = cv2.waitKey(1) & 0xFF
            
            if not handle_key(key, state): 
                break

    finally:
        logger.info("Cleaning up resources...")
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        main()
    except cv2.error as e:
        logger.critical(f"engine error OpenCV: {e}")
        sys.exit(1)
    except RuntimeError as e:
        logger.critical(f"hardware error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Ctrl + c exit.")
        sys.exit(0)
    except Exception as e:
        logger.critical(f"ERROR {e}")
        traceback.print_exc()
        sys.exit(1)
