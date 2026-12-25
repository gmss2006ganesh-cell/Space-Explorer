import cv2
import mediapipe as mp
import numpy as np
import time
import math

# pip install opencv-python mediapipe numpy

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ─── Gesture Classifier ───────────────────────────────────────────────────────

def is_finger_extended(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y - 0.02

def classify_gesture(landmarks):
    # Finger tip and pip indices
    fingers = {
        'index':  (8,  6),
        'middle': (12, 10),
        'ring':   (16, 14),
        'pinky':  (20, 18),
    }

    extended = {name: is_finger_extended(landmarks, tip, pip)
                for name, (tip, pip) in fingers.items()}

    thumb_extended = abs(landmarks[4].x - landmarks[3].x) > 0.04

    # Spider-Man pose: index UP, middle DOWN, ring DOWN, pinky UP, thumb OUT
    if (extended['index'] and
        not extended['middle'] and
        not extended['ring'] and
        extended['pinky'] and
        thumb_extended):
        return 'SHOOT'

    if not any(extended.values()):
        return 'FIST'

    if all(extended.values()):
        return 'OPEN'

    return 'OTHER'

# ─── Web Animation ────────────────────────────────────────────────────────────

class WebThread:
    def __init__(self, start, direction, length=120, color=(180, 180, 255)):
        self.start = start
        self.direction = direction
        self.length = length
        self.color = color
        self.alpha = 1.0
        self.born = time.time()

    def draw(self, frame):
        age = time.time() - self.born
        self.alpha = max(0, 1.0 - age * 3)
        if self.alpha <= 0:
            return False
        end = (
            int(self.start[0] + math.cos(self.direction) * self.length),
            int(self.start[1] + math.sin(self.direction) * self.length)
        )
        overlay = frame.copy()
        cv2.line(overlay, self.start, end, self.color, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0, frame)
        return True


class WebShooterFX:
    def __init__(self):
        self.threads = []
        self.last_fire = 0
        self.web_count = 0

    def fire(self, wrist_pos):
        now = time.time()
        if now - self.last_fire < 0.6:
            return
        self.last_fire = now
        self.web_count += 1

        # Shoot 4 web threads in a spread
        for i in range(4):
            base_angle = -math.pi / 2   # straight up
            angle = base_angle + (i - 1.5) * 0.25
            length = 100 + np.random.randint(0, 60)
            color = (
                180 + np.random.randint(-20, 20),
                180 + np.random.randint(-20, 20),
                255
            )
            self.threads.append(WebThread(wrist_pos, angle, length, color))

        print(f"\r  THWIP! Webs fired: {self.web_count}", end='', flush=True)

    def update(self, frame):
        self.threads = [t for t in self.threads if t.draw(frame)]

# ─── HUD Overlay ──────────────────────────────────────────────────────────────

GESTURE_COLORS = {
    'SHOOT': (200, 180, 255),
    'FIST':  (100, 180, 255),
    'OPEN':  (100, 255, 180),
    'OTHER': (180, 180, 180),
}

GESTURE_LABELS = {
    'SHOOT': 'THWIP! shooting web!',
    'FIST':  'reloading...',
    'OPEN':  'idle - open palm',
    'OTHER': 'gesture not recognized',
}

def draw_hud(frame, gesture, web_count, fps):
    h, w = frame.shape[:2]
    color = GESTURE_COLORS.get(gesture, (180, 180, 180))
    label = GESTURE_LABELS.get(gesture, '')

    # Gesture label
    cv2.putText(frame, label, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    # Web count
    cv2.putText(frame, f'Webs: {web_count}', (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f'FPS: {fps:.0f}', (w - 90, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    # Instructions box
    instructions = [
        'Make SPIDER-MAN hand pose to shoot!',
        'Index + Pinky UP, Middle + Ring DOWN',
        'Press Q to quit',
    ]
    for i, line in enumerate(instructions):
        cv2.putText(frame, line, (15, h - 70 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)

# ─── Main Loop ────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  SPIDER-MAN WEB SHOOTER - Python Edition")
    print("=" * 50)
    print("  Make the Spider-Man hand pose to shoot webs!")
    print("  Index + Pinky UP, Middle + Ring curled DOWN")
    print("  Press Q in the window to quit")
    print()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    fx = WebShooterFX()
    prev_time = time.time()

    with mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)   # mirror so it feels natural
            h, w = frame.shape[:2]

            # Hand detection
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            gesture = 'OTHER'
            wrist_pos = (w // 2, h // 2)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw skeleton
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(150, 150, 255), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(200, 200, 255), thickness=1),
                    )

                    lm = hand_landmarks.landmark
                    gesture = classify_gesture(lm)

                    # Wrist position for web origin
                    wrist_pos = (int(lm[0].x * w), int(lm[0].y * h))

                    if gesture == 'SHOOT':
                        fx.fire(wrist_pos)

            # Update web animation
            fx.update(frame)

            # FPS
            now = time.time()
            fps = 1.0 / max(now - prev_time, 0.001)
            prev_time = now

            # Draw HUD
            draw_hud(frame, gesture, fx.web_count, fps)

            cv2.imshow('Spider-Man Web Shooter', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n\nTotal webs fired: {fx.web_count}. GG bro!")


if __name__ == '__main__':
    main()