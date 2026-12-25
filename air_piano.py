"""
Air Piano / Drum Kit - Play music by waving your hands in the air!
---------------------------------------------------------------------
Uses MediaPipe's HandLandmarker (new Tasks API) to track fingertips via
webcam, divides the screen into colored zones (piano keys or drum pads),
and plays a sound the instant a fingertip enters a zone.

NOTE: This uses MediaPipe's newer "Tasks" API (HandLandmarker) instead of
the older "solutions.hands" API, because some MediaPipe builds (e.g. on
Python 3.14 / Windows) only ship the Tasks API. This script will
auto-download the required hand_landmarker.task model file (~8MB) the
first time you run it.

No real piano/drum samples needed - sounds are generated on the fly
using simple sine-wave synthesis (numpy) and played via sounddevice.

Install:
    pip install opencv-python mediapipe numpy sounddevice

Run:
    python air_piano.py

Controls:
    - Press 'p' to switch to PIANO mode (8 notes, C major scale)
    - Press 'd' to switch to DRUM mode (kick, snare, hi-hat, etc.)
    - Press 'q' to quit
    - Just move your fingertips over the colored zones to play!
"""

import os
import time
import traceback
import urllib.request
import queue

import cv2
import numpy as np
import sounddevice as sd
import threading

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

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
#  AUDIO SETUP - single background player thread + queue
#  (avoids spawning many overlapping sd.play() threads, which
#   can crash/hang some Windows audio drivers when triggered fast)
# ===========================================================
SAMPLE_RATE = 44100
_audio_queue = queue.Queue()
_audio_stop = False


def _audio_worker():
    while not _audio_stop:
        try:
            audio = _audio_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        try:
            sd.play(audio, SAMPLE_RATE)
            sd.wait()  # block this worker thread until the sound finishes
        except Exception as e:
            print(f"[audio warning] {e}")


_audio_thread = threading.Thread(target=_audio_worker, daemon=True)
_audio_thread.start()


def play_async(audio):
    """Queue audio for playback without blocking the main loop."""
    try:
        if _audio_queue.qsize() < 6:  # avoid unbounded buildup if spammed
            _audio_queue.put_nowait(audio)
    except Exception as e:
        print(f"[audio queue warning] {e}")


def generate_tone(frequency, duration=0.35):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)
    wave = np.sin(frequency * t * 2 * np.pi)
    envelope = np.linspace(1, 0, len(t)) ** 1.5
    audio = (wave * envelope * 0.5).astype(np.float32)
    return audio


def generate_drum(kind):
    duration = 0.25
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)

    if kind == "kick":
        freq = np.linspace(150, 40, len(t))
        wave = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE)
        envelope = np.exp(-6 * t / duration)
    elif kind == "snare":
        wave = np.random.uniform(-1, 1, len(t))
        envelope = np.exp(-8 * t / duration)
    elif kind == "hihat":
        wave = np.random.uniform(-1, 1, len(t))
        envelope = np.exp(-20 * t / duration)
    elif kind == "clap":
        wave = np.random.uniform(-1, 1, len(t))
        envelope = (np.sin(30 * t) ** 2) * np.exp(-10 * t / duration)
    else:
        wave = np.sin(220 * t * 2 * np.pi)
        envelope = np.exp(-5 * t / duration)

    audio = (wave * envelope * 0.6).astype(np.float32)
    return audio


# ===========================================================
#  NOTE FREQUENCIES (C major scale) for Piano mode
# ===========================================================
PIANO_NOTES = [
    ("C", 261.63), ("D", 293.66), ("E", 329.63), ("F", 349.23),
    ("G", 392.00), ("A", 440.00), ("B", 493.88), ("C2", 523.25)
]
piano_sounds = [generate_tone(freq) for _, freq in PIANO_NOTES]

DRUM_KINDS = [
    ("KICK", "kick"), ("SNARE", "snare"), ("HI-HAT", "hihat"),
    ("CLAP", "clap"), ("TOM", "tone"), ("RIM", "snare"),
    ("CRASH", "hihat"), ("BASS", "kick")
]
drum_sounds = [generate_drum(kind) for _, kind in DRUM_KINDS]

ZONE_COLORS = [
    (255, 99, 132), (255, 159, 64), (255, 205, 86), (75, 192, 192),
    (54, 162, 235), (153, 102, 255), (201, 203, 207), (255, 99, 255)
]


class Zone:
    def __init__(self, x1, y1, x2, y2, label, color, sound):
        self.x1, self.y1, self.x2, self.y2 = x1, y1, x2, y2
        self.label = label
        self.color = color
        self.sound = sound
        self.active_timer = 0

    def contains(self, px, py):
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2

    def trigger(self):
        play_async(self.sound)
        self.active_timer = 8


def build_zones(mode, W, H):
    zones = []
    cols, rows = 4, 2
    zone_w = W // cols
    zone_h = (H - 100) // rows
    start_y = 100

    if mode == "piano":
        labels = [n for n, _ in PIANO_NOTES]
        sounds = piano_sounds
    else:
        labels = [n for n, _ in DRUM_KINDS]
        sounds = drum_sounds

    i = 0
    for r in range(rows):
        for c in range(cols):
            x1 = c * zone_w
            y1 = start_y + r * zone_h
            x2 = x1 + zone_w
            y2 = y1 + zone_h
            zones.append(Zone(x1, y1, x2, y2, labels[i], ZONE_COLORS[i], sounds[i]))
            i += 1
    return zones


# Fingertip landmark indices (same numbering as the old solutions API)
FINGER_TIPS = [4, 8, 12, 16, 20]


def main():
    ensure_model()

    # ---- Quick audio self-test so we know immediately if sound output works ----
    try:
        print("Audio devices available:")
        print(sd.query_devices())
        print(f"\nDefault output device: {sd.default.device}")
        print("Playing test beep...")
        test_tone = generate_tone(440, 0.3)
        sd.play(test_tone, SAMPLE_RATE)
        sd.wait()
        print("If you heard a beep, audio works! If not, check your default playback device.\n")
    except Exception as e:
        print(f"[audio self-test failed] {e}")
        traceback.print_exc()

    base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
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

    mode = "piano"
    zones = build_zones(mode, W, H)

    last_zone_per_finger = {}
    start_time = time.time()
    last_timestamp_ms = -1

    print("Air Piano/Drum Kit started!")
    print("Press 'p' = Piano mode, 'd' = Drum mode, 'q' = quit")

    while True:
        try:
            ret, frame = cap.read()
            if not ret:
                print("[warning] Failed to read a frame from webcam, retrying...")
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Use real elapsed time so timestamps are always strictly increasing
            # (required by MediaPipe's VIDEO running mode) even if a frame is slow.
            timestamp_ms = int((time.time() - start_time) * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # Draw zone grid
            overlay = frame.copy()
            for zone in zones:
                color = zone.color
                alpha_color = tuple(int(c * (1.0 if zone.active_timer > 0 else 0.25)) for c in color)
                cv2.rectangle(overlay, (zone.x1, zone.y1), (zone.x2, zone.y2), alpha_color,
                              -1 if zone.active_timer > 0 else 2)
                if zone.active_timer > 0:
                    zone.active_timer -= 1
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

            for zone in zones:
                cv2.rectangle(frame, (zone.x1, zone.y1), (zone.x2, zone.y2), zone.color, 3)
                text_x = zone.x1 + (zone.x2 - zone.x1) // 2 - 20
                text_y = zone.y1 + (zone.y2 - zone.y1) // 2
                cv2.putText(frame, zone.label, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            current_zone_per_finger = {}

            if result.hand_landmarks:
                for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
                    for lm in hand_landmarks:
                        px, py = int(lm.x * W), int(lm.y * H)
                        cv2.circle(frame, (px, py), 3, (0, 200, 0), -1)

                    for tip_idx in FINGER_TIPS:
                        lm = hand_landmarks[tip_idx]
                        px, py = int(lm.x * W), int(lm.y * H)
                        finger_key = f"{hand_idx}_{tip_idx}"

                        cv2.circle(frame, (px, py), 10, (0, 255, 255), -1)
                        cv2.circle(frame, (px, py), 10, (0, 0, 0), 2)

                        found_zone = None
                        for zone in zones:
                            if zone.contains(px, py):
                                found_zone = zone
                                break

                        current_zone_per_finger[finger_key] = found_zone

                        prev_zone = last_zone_per_finger.get(finger_key)
                        if found_zone is not None and found_zone is not prev_zone:
                            found_zone.trigger()

            last_zone_per_finger = current_zone_per_finger

            # Top HUD
            cv2.rectangle(frame, (0, 0), (W, 90), (20, 20, 20), -1)
            mode_label = "PIANO MODE" if mode == "piano" else "DRUM MODE"
            cv2.putText(frame, mode_label, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(frame, "P: Piano   D: Drums   Q: Quit", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            cv2.imshow("Air Piano / Drum Kit", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p') and mode != "piano":
                mode = "piano"
                zones = build_zones(mode, W, H)
                last_zone_per_finger = {}
            elif key == ord('d') and mode != "drum":
                mode = "drum"
                zones = build_zones(mode, W, H)
                last_zone_per_finger = {}

        except Exception:
            # Print the FULL error instead of letting the program die silently,
            # so we can see exactly what went wrong if it happens again.
            print("\n[ERROR] Something went wrong on this frame:")
            traceback.print_exc()
            print("Continuing to next frame...\n")
            time.sleep(0.1)
            continue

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