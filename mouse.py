"""
Virtual Mouse - Control your cursor with hand gestures, no mouse needed!
---------------------------------------------------------------------------
Uses MediaPipe's HandLandmarker (Tasks API) to track your hand via webcam:
    - Move your INDEX FINGER to move the cursor
    - Pinch your THUMB and INDEX FINGER together to CLICK
    - Pinch and hold + move = DRAG
    - Pinch with thumb + middle finger = RIGHT CLICK

Uses the new MediaPipe Tasks API (not the older "solutions" API), since
some MediaPipe builds (e.g. Python 3.14 on Windows) only ship the Tasks
API. Auto-downloads the required model file (~8MB) on first run.

Install:
    pip install opencv-python mediapipe numpy pyautogui

Run:
    python virtual_mouse.py

Controls:
    - Press 'q' (with the camera window focused) to quit
    - Move your hand within the green ROI box shown on screen
"""

import os
import time
import traceback
import urllib.request

import cv2
import numpy as np
import pyautogui

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# Disable pyautogui's built-in failsafe pause/exception when cursor hits
# screen corners - we want smooth continuous control instead.
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # no artificial delay between pyautogui calls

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
#  LANDMARK INDICES (MediaPipe hand model, 21 points)
# ===========================================================
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12

# ===========================================================
#  SMOOTHING - reduces cursor jitter
# ===========================================================
class Smoother:
    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = x, y
        else:
            self.x = self.alpha * x + (1 - self.alpha) * self.x
            self.y = self.alpha * y + (1 - self.alpha) * self.y
        return self.x, self.y


def distance(p1, p2):
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5


def main():
    ensure_model()

    screen_w, screen_h = pyautogui.size()
    print(f"Screen resolution detected: {screen_w}x{screen_h}")

    base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,  # only need one hand for mouse control
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        return
    H, W = frame.shape[:2]

    # Region Of Interest (ROI) inside the webcam frame that maps to the
    # FULL screen. A SMALLER box means LESS hand movement needed to reach
    # screen edges, which makes control feel easier and faster.
    margin_x, margin_y = int(W * 0.22), int(H * 0.22)
    roi_x1, roi_y1 = margin_x, margin_y
    roi_x2, roi_y2 = W - margin_x, H - margin_y

    smoother = Smoother(alpha=0.18)  # lower = smoother/slower, higher = snappier/jittery

    PINCH_THRESHOLD = 55         # pixel distance to register a pinch (click) - bigger = easier to trigger
    PINCH_RELEASE_THRESHOLD = 65  # must separate further than this to "release" - prevents flicker
    is_left_pinching = False
    is_right_pinching = False
    is_dragging = False

    start_time = time.time()
    last_timestamp_ms = -1

    print("Virtual Mouse started!")
    print("Move INDEX finger to move cursor.")
    print("Pinch THUMB+INDEX to left-click/drag. Pinch THUMB+MIDDLE to right-click.")
    print("Press 'q' (with camera window focused) to quit.")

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

            # Draw ROI box
            cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 0), 2)

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]

                # Pixel positions of key landmarks
                thumb_px = (int(hand[THUMB_TIP].x * W), int(hand[THUMB_TIP].y * H))
                index_px = (int(hand[INDEX_TIP].x * W), int(hand[INDEX_TIP].y * H))
                middle_px = (int(hand[MIDDLE_TIP].x * W), int(hand[MIDDLE_TIP].y * H))

                # ---- Move cursor based on index fingertip position ----
                # Map from ROI box -> full screen coordinates
                clamped_x = min(max(index_px[0], roi_x1), roi_x2)
                clamped_y = min(max(index_px[1], roi_y1), roi_y2)

                norm_x = (clamped_x - roi_x1) / (roi_x2 - roi_x1)
                norm_y = (clamped_y - roi_y1) / (roi_y2 - roi_y1)

                target_x = norm_x * screen_w
                target_y = norm_y * screen_h

                # Use tighter smoothing while dragging (more precision),
                # looser/faster smoothing while just moving (more responsive)
                smoother.alpha = 0.12 if is_dragging else 0.3
                smooth_x, smooth_y = smoother.update(target_x, target_y)
                pyautogui.moveTo(smooth_x, smooth_y)

                # ---- Detect pinches (with hysteresis to prevent flicker) ----
                left_dist = distance(thumb_px, index_px)
                right_dist = distance(thumb_px, middle_px)

                # LEFT CLICK / DRAG (thumb + index pinch)
                if not is_left_pinching and left_dist < PINCH_THRESHOLD:
                    is_left_pinching = True
                    pyautogui.mouseDown()
                    is_dragging = True
                elif is_left_pinching and left_dist > PINCH_RELEASE_THRESHOLD:
                    is_left_pinching = False
                    pyautogui.mouseUp()
                    is_dragging = False

                if is_left_pinching:
                    cv2.line(frame, thumb_px, index_px, (0, 255, 0), 3)

                # RIGHT CLICK (thumb + middle pinch) - only if not already
                # left-pinching, to avoid both triggering simultaneously
                if not is_left_pinching:
                    if not is_right_pinching and right_dist < PINCH_THRESHOLD:
                        is_right_pinching = True
                        pyautogui.click(button='right')
                        cv2.line(frame, thumb_px, middle_px, (0, 100, 255), 3)
                    elif is_right_pinching and right_dist > PINCH_RELEASE_THRESHOLD:
                        is_right_pinching = False
                else:
                    is_right_pinching = False

                # Draw fingertip markers
                cv2.circle(frame, thumb_px, 10, (255, 0, 255), -1)
                cv2.circle(frame, index_px, 10, (0, 255, 255), -1)
                cv2.circle(frame, middle_px, 10, (255, 150, 0), -1)

                # Visual pinch-distance gauge (helps you learn how close to pinch)
                gauge_x, gauge_y, gauge_w, gauge_h = 20, H - 40, 200, 14
                pinch_progress = max(0.0, min(1.0, 1 - (left_dist / 150)))
                cv2.rectangle(frame, (gauge_x, gauge_y), (gauge_x + gauge_w, gauge_y + gauge_h), (60, 60, 60), -1)
                bar_color = (0, 255, 0) if is_left_pinching else (0, 200, 255)
                cv2.rectangle(frame, (gauge_x, gauge_y),
                              (gauge_x + int(gauge_w * pinch_progress), gauge_y + gauge_h), bar_color, -1)
                cv2.putText(frame, "Pinch", (gauge_x, gauge_y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                status = "DRAGGING" if is_dragging else ("LEFT CLICK" if is_left_pinching else "")
                if status:
                    cv2.putText(frame, status, (20, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                # No hand detected - release any held click to avoid stuck-drag
                if is_left_pinching:
                    pyautogui.mouseUp()
                    is_left_pinching = False
                    is_dragging = False

            # HUD
            cv2.rectangle(frame, (0, 0), (W, 90), (20, 20, 20), -1)
            cv2.putText(frame, "VIRTUAL MOUSE", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, "Pinch thumb+index=click | thumb+middle=right-click | Q=quit",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            cv2.imshow("Virtual Mouse", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        except Exception:
            print("\n[ERROR] Something went wrong on this frame:")
            traceback.print_exc()
            # Make sure we don't leave the mouse button stuck down
            if is_left_pinching:
                try:
                    pyautogui.mouseUp()
                except Exception:
                    pass
                is_left_pinching = False
                is_dragging = False
            time.sleep(0.1)
            continue

    if is_left_pinching:
        pyautogui.mouseUp()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n[FATAL ERROR] The program crashed:")
        traceback.print_exc()
    finally:
        print("\nPress Enter to close this window...")
        input()