"""
Air Keyboard - Type by pointing at floating QWERTY keys with your finger!
---------------------------------------------------------------------------
How it works:
    1. MediaPipe HandLandmarker tracks your index fingertip in real-time.
    2. A full QWERTY keyboard is drawn on screen as colored key zones.
    3. When your index fingertip ENTERS a key zone (hover detection),
       a countdown "dwell timer" bar appears on that key.
    4. Hold still over the key until the bar fills -> the key FIRES.
    5. Fired keys are typed into whatever app is active (uses pyautogui).

We use DWELL-TO-SELECT (hover + wait) instead of pinch-to-click, because:
    - It's much more reliable for keyboard input (typing is about position
      more than gesture)
    - You can type single-handed without any secondary gesture
    - Easier to learn - if you can point, you can type

Install:
    python -m pip install opencv-python mediapipe numpy pyautogui

Run:
    python air_keyboard.py

Controls:
    - Point your INDEX FINGER at a key and HOLD STILL for ~0.8 seconds
    - The key lights up and a fill bar shows progress
    - Once full -> the key is typed into your active window
    - Press physical 'ESC' key to quit (since Q would just type 'q'!)
    - Press physical 'TAB' to clear the text display area

Special keys on the keyboard:
    SPACE, BACK (backspace), ENTER, SHIFT (toggle caps), CLEAR (clears display)
"""

import os
import time
import traceback
import urllib.request
import threading

import cv2
import numpy as np
import pyautogui

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# ===========================================================
#  AUTO-DOWNLOAD THE HAND LANDMARKER MODEL (first run only)
# ===========================================================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (one-time, ~8MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


# ===========================================================
#  KEYBOARD LAYOUT
# ===========================================================
ROWS = [
    ['`', '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=', 'BACK'],
    ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '[', ']', '\\'],
    ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L', ';', "'", 'ENTER'],
    ['SHIFT', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', ',', '.', '/', 'SHIFT'],
    ['CLEAR', 'SPACE', 'SPACE', 'SPACE', 'SPACE', 'SPACE', 'SPACE', 'SPACE', 'SPACE'],
]

# pyautogui key names for special keys
SPECIAL_KEY_MAP = {
    'BACK': 'backspace',
    'ENTER': 'enter',
    'SHIFT': None,       # handled manually (toggle)
    'SPACE': 'space',
    'CLEAR': None,       # handled manually (clear text display)
}

# Colors for different key types
COLOR_NORMAL   = (60, 60, 80)
COLOR_SPECIAL  = (80, 50, 100)
COLOR_SPACE    = (50, 80, 50)
COLOR_HOVER    = (0, 180, 255)
COLOR_FIRED    = (0, 255, 100)
COLOR_TEXT_BG  = (20, 20, 30)


class Key:
    def __init__(self, label, x, y, w, h):
        self.label = label
        self.x, self.y, self.w, self.h = x, y, w, h
        self.dwell = 0.0       # 0.0 -> 1.0 fill progress
        self.fired_timer = 0   # frames to show "fired" flash
        self.hovering = False

    def contains(self, px, py):
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def base_color(self):
        if self.label == 'SPACE':
            return COLOR_SPACE
        if self.label in SPECIAL_KEY_MAP:
            return COLOR_SPECIAL
        return COLOR_NORMAL


def build_keyboard(screen_w, screen_h, kb_top_offset=0.18):
    """
    Build a list of Key objects laid out as a QWERTY keyboard.
    Keyboard fills most of the frame with large easy-to-hit keys.
    """
    keys = []
    padding = 6
    kb_x0 = 8
    kb_y0 = int(screen_h * kb_top_offset)
    available_h = screen_h - kb_y0 - 10
    key_h = int(available_h / len(ROWS)) - padding

    for row_idx, row in enumerate(ROWS):
        y = kb_y0 + row_idx * (key_h + padding)

        # Count "units" in this row (SPACE=6, BACK/ENTER/SHIFT/CLEAR=2, normal=1)
        def units(label):
            if label == 'SPACE':   return 0  # handled separately
            if label in ('BACK',): return 2.2
            if label == 'ENTER':   return 2.2
            if label == 'SHIFT':   return 2.0
            if label == 'CLEAR':   return 2.2
            return 1.0

        # Deduplicate SPACE key
        unique_row = []
        seen_space = False
        for label in row:
            if label == 'SPACE':
                if not seen_space:
                    unique_row.append('SPACE')
                    seen_space = True
            else:
                unique_row.append(label)

        # Calculate total units
        total_units = sum(units(l) for l in unique_row if l != 'SPACE')
        space_count = row.count('SPACE')
        # Space fills remaining width
        available_w = screen_w - kb_x0 * 2
        unit_w = available_w / (total_units + (6.0 if space_count > 0 else 0))

        cur_x = kb_x0
        space_added = False
        for label in row:
            if label == 'SPACE':
                if not space_added:
                    w = int(unit_w * 6.0)
                    keys.append(Key('SPACE', cur_x, y, w, key_h))
                    cur_x += w + padding
                    space_added = True
            else:
                w = int(unit_w * units(label)) - padding
                keys.append(Key(label, cur_x, y, w, key_h))
                cur_x += w + padding

    return keys


def draw_key(frame, key, shift_on):
    x, y, w, h = key.x, key.y, key.w, key.h

    if key.fired_timer > 0:
        bg = COLOR_FIRED
        key.fired_timer -= 1
    elif key.hovering:
        bg = COLOR_HOVER
    else:
        bg = key.base_color()

    # Key background with rounded corners
    cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 220), 1)

    # Top highlight stripe
    cv2.rectangle(frame, (x + 1, y + 1), (x + w - 1, y + 6), (255, 255, 255, 30), -1)

    # Dwell fill bar at bottom of key
    if key.hovering and key.dwell > 0:
        bar_w = int(w * key.dwell)
        cv2.rectangle(frame, (x, y + h - 5), (x + bar_w, y + h), (0, 255, 200), -1)

    # Key label text
    label = key.label
    if label not in SPECIAL_KEY_MAP and shift_on:
        label = label.upper()
    elif label == 'BACK':
        label = '<--'
    elif label == 'ENTER':
        label = 'ENTER'
    elif label == 'CLEAR':
        label = 'CLR'
    elif label == 'SHIFT':
        label = 'SHIFT' if not shift_on else 'SHIFT^'

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Scale font based on key size - bigger keys get bigger text
    scale = min(0.75, max(0.45, h / 80))
    if len(label) > 4:
        scale *= 0.75
    thickness = 2 if scale > 0.55 else 1
    text_size = cv2.getTextSize(label, font, scale, thickness)[0]
    tx = x + (w - text_size[0]) // 2
    ty = y + (h + text_size[1]) // 2 - 3
    # Shadow for readability
    cv2.putText(frame, label, (tx+1, ty+1), font, scale, (0, 0, 0), thickness+1, cv2.LINE_AA)
    cv2.putText(frame, label, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def type_key(label, shift_on, typed_text):
    """Fire a key: send to OS via pyautogui, return updated (shift_on, typed_text)."""
    if label == 'BACK':
        pyautogui.press('backspace')
        if typed_text:
            typed_text = typed_text[:-1]
    elif label == 'ENTER':
        pyautogui.press('enter')
        typed_text += '\n'
    elif label == 'SPACE':
        pyautogui.press('space')
        typed_text += ' '
    elif label == 'SHIFT':
        shift_on = not shift_on
    elif label == 'CLEAR':
        typed_text = ''
    else:
        char = label.upper() if shift_on else label.lower()
        pyautogui.typewrite(char, interval=0)
        typed_text += char
        if shift_on:
            shift_on = False  # auto-release shift after one key
    return shift_on, typed_text


# ===========================================================
#  SMOOTHING for fingertip position
# ===========================================================
class Smoother:
    def __init__(self, alpha=0.4):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = float(x), float(y)
        else:
            self.x = self.alpha * x + (1 - self.alpha) * self.x
            self.y = self.alpha * y + (1 - self.alpha) * self.y
        return int(self.x), int(self.y)


# ===========================================================
#  MAIN
# ===========================================================
def main():
    ensure_model()

    base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Set webcam to a larger resolution for more key space
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        return
    H, W = frame.shape[:2]
    print(f"Camera resolution: {W}x{H}")

    keys = build_keyboard(W, H, kb_top_offset=0.18)
    smoother = Smoother(alpha=0.45)

    DWELL_TIME = 0.8       # seconds to hold over a key to fire it
    COOLDOWN_TIME = 0.4    # seconds before the same key can fire again

    shift_on = False
    typed_text = ""
    key_cooldowns = {}     # label -> last_fire_time
    current_hover_key = None
    hover_start_time = None

    start_time = time.time()
    last_timestamp_ms = -1

    print("Air Keyboard started!")
    print("Point your index finger at a key and hold still to type.")
    print("Press physical ESC to quit.")

    while True:
        try:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.time() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # Darken the camera image a bit so the keyboard is readable on top
            frame = (frame * 0.45).astype(np.uint8)

            fingertip_px = None
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                raw_x = int(lm[8].x * W)   # index fingertip
                raw_y = int(lm[8].y * H)
                fx, fy = smoother.update(raw_x, raw_y)
                fingertip_px = (fx, fy)

                # Draw all hand landmarks lightly
                for l in lm:
                    cv2.circle(frame, (int(l.x * W), int(l.y * H)), 2, (100, 200, 100), -1)

                # Draw fingertip
                cv2.circle(frame, fingertip_px, 14, (0, 255, 255), -1)
                cv2.circle(frame, fingertip_px, 14, (0, 0, 0), 2)
                cv2.putText(frame, "^", (fx - 5, fy - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            now = time.time()

            # ---- Dwell detection ----
            hit_key = None
            if fingertip_px:
                for key in keys:
                    if key.contains(*fingertip_px):
                        hit_key = key
                        break

            for key in keys:
                key.hovering = False
                if key.fired_timer <= 0:
                    key.dwell = 0.0

            if hit_key is not None:
                # Check cooldown
                last_fire = key_cooldowns.get(hit_key.label, 0)
                on_cooldown = (now - last_fire) < COOLDOWN_TIME

                if not on_cooldown:
                    hit_key.hovering = True

                    if current_hover_key is not hit_key:
                        current_hover_key = hit_key
                        hover_start_time = now
                        hit_key.dwell = 0.0
                    else:
                        elapsed = now - hover_start_time
                        hit_key.dwell = min(1.0, elapsed / DWELL_TIME)

                        if hit_key.dwell >= 1.0:
                            # FIRE!
                            shift_on, typed_text = type_key(hit_key.label, shift_on, typed_text)
                            hit_key.fired_timer = 12
                            hit_key.dwell = 0.0
                            key_cooldowns[hit_key.label] = now
                            current_hover_key = None
                            hover_start_time = None
            else:
                current_hover_key = None
                hover_start_time = None

            # ---- Draw keyboard ----
            for key in keys:
                draw_key(frame, key, shift_on)

            # ---- Text display strip ----
            text_strip_h = 55
            cv2.rectangle(frame, (0, 0), (W, text_strip_h), COLOR_TEXT_BG, -1)
            cv2.rectangle(frame, (0, text_strip_h), (W, text_strip_h + 3), (80, 80, 180), -1)

            # Show last 60 chars so it always fits
            display_text = typed_text[-60:] if len(typed_text) > 60 else typed_text
            cv2.putText(frame, display_text + "|", (12, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

            # Shift indicator
            if shift_on:
                cv2.putText(frame, "SHIFT ON", (W - 130, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

            # Instruction footer
            cv2.putText(frame, "Hold finger over key to type | ESC = quit",
                        (10, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

            cv2.imshow("Air Keyboard", frame)

            key_pressed = cv2.waitKey(1) & 0xFF
            if key_pressed == 27:  # ESC
                break

        except Exception:
            print("\n[ERROR] Frame error:")
            traceback.print_exc()
            time.sleep(0.1)
            continue

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n[FATAL ERROR]")
        traceback.print_exc()
    finally:
        print("\nPress Enter to close...")
        input()