"""
Invisible Cloak - The classic "Harry Potter" magic trick using OpenCV!
---------------------------------------------------------------------------
How it works (the actual magic, explained):
    1. First, we capture a few frames of the EMPTY background (you step
       out of frame) and average them into a clean reference image.
    2. Then, as you wave a solid-colored cloth (red works great, but you
       can use any color not present elsewhere in the room/your clothes),
       OpenCV creates a "mask" of exactly which pixels are that color.
    3. Wherever the mask says "this pixel is the cloak", we replace it
       with the SAME pixel location from the background image we saved
       in step 1 - making it look like that part of you has vanished!
    4. Everywhere else, we just show the normal live camera feed.

This is literally the same skin-masking technique from your hand
detection script (cv2.inRange + HSV color space) - just used to make
something disappear instead of detecting it.

Install:
    pip install opencv-python numpy

Run:
    python invisible_cloak.py

Controls:
    - When it starts: STEP OUT OF FRAME for ~3 seconds while it captures
      the background (a countdown will show on screen).
    - Then step back in holding a solid-colored cloth/cloth (red recommended).
    - Press 'b' to RE-CAPTURE the background at any time (e.g. if it
      looks wrong, or someone walks into frame during the background grab).
    - Press 'c' to cycle through preset colors (Red / Blue / Green) if
      your cloak material isn't red.
    - Press 'q' to quit.
"""

import cv2
import numpy as np
import time

# ===========================================================
#  COLOR PRESETS (HSV ranges) - press 'c' in-app to cycle these
# ===========================================================
COLOR_PRESETS = [
    {
        "name": "RED",
        # Red wraps around the HSV hue circle (0 and 180), so we need TWO ranges
        "ranges": [
            (np.array([0, 120, 70]), np.array([10, 255, 255])),
            (np.array([170, 120, 70]), np.array([180, 255, 255])),
        ]
    },
    {
        "name": "BLUE",
        "ranges": [
            (np.array([94, 80, 2]), np.array([126, 255, 255])),
        ]
    },
    {
        "name": "GREEN",
        "ranges": [
            (np.array([35, 80, 40]), np.array([85, 255, 255])),
        ]
    },
]


def build_mask(hsv_frame, preset):
    """Combine all HSV ranges for the chosen color preset into one mask."""
    mask = None
    for lower, upper in preset["ranges"]:
        part = cv2.inRange(hsv_frame, lower, upper)
        mask = part if mask is None else (mask | part)

    # Clean up the mask: remove noise, fill small holes
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    return mask


def capture_background(cap, num_frames=40):
    """Capture and average several frames to get a clean, noise-free background."""
    print("Capturing background... STAY OUT OF FRAME!")
    frames = []
    for i in range(num_frames):
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            frames.append(frame.astype(np.float32))
        time.sleep(0.01)
    background = np.mean(frames, axis=0).astype(np.uint8)
    print("Background captured!")
    return background


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Warm up the camera (first few frames are often dark/unfocused)
    for _ in range(20):
        cap.read()

    preset_idx = 0

    # ---- Countdown before capturing background ----
    countdown_seconds = 3
    start = time.time()
    while time.time() - start < countdown_seconds:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        remaining = countdown_seconds - (time.time() - start)
        cv2.putText(frame, "STEP OUT OF FRAME!", (60, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(frame, f"Capturing background in {remaining:.1f}s", (60, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("Invisible Cloak", frame)
        cv2.waitKey(1)

    background = capture_background(cap)

    print("Invisible Cloak active! Hold up your colored cloth.")
    print("Press 'b' to re-capture background, 'c' to change color, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        preset = COLOR_PRESETS[preset_idx]
        mask = build_mask(hsv, preset)
        mask_inv = cv2.bitwise_not(mask)

        # Parts of the frame that ARE the cloak -> replaced with background
        cloak_area = cv2.bitwise_and(background, background, mask=mask)
        # Parts of the frame that are NOT the cloak -> show live feed normally
        visible_area = cv2.bitwise_and(frame, frame, mask=mask_inv)

        # Combine: cloak area shows background, everything else shows you
        final_output = cv2.add(cloak_area, visible_area)

        # HUD
        cv2.putText(final_output, f"Cloak Color: {preset['name']}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(final_output, "B: Recapture BG | C: Change Color | Q: Quit", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow("Invisible Cloak", final_output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            # Re-capture background (step out of frame first!)
            countdown_seconds = 3
            start = time.time()
            while time.time() - start < countdown_seconds:
                ret, f2 = cap.read()
                if not ret:
                    continue
                f2 = cv2.flip(f2, 1)
                remaining = countdown_seconds - (time.time() - start)
                cv2.putText(f2, "STEP OUT OF FRAME!", (60, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.putText(f2, f"Re-capturing in {remaining:.1f}s", (60, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.imshow("Invisible Cloak", f2)
                cv2.waitKey(1)
            background = capture_background(cap)
        elif key == ord('c'):
            preset_idx = (preset_idx + 1) % len(COLOR_PRESETS)
            print(f"Switched to color: {COLOR_PRESETS[preset_idx]['name']}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()