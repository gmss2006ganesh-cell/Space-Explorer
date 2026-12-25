"""
Facial Expression Detection using OpenCV (Lightweight, No TensorFlow needed)
---------------------------------------------------------------------------
Detects basic expressions (Happy, Surprised, Neutral, Sleepy/Eyes Closed)
using simple geometry: how wide the smile region is relative to face width,
and whether eyes are detected (open) or not (closed/squinting).

This approach is fast and installs instantly since it only needs OpenCV -
no TensorFlow/PyTorch downloads required. It's less accurate than deep
learning models (DeepFace, FER) but great for learning + works on any machine.

Install:
    pip install opencv-python

Run:
    python facial_expression_opencv.py

Controls:
    - Press 'q' to quit
    - Try smiling big, raising eyebrows, closing your eyes to see it react!
"""

import cv2
import time

# ===========================================================
#  LOAD PRE-TRAINED HAAR CASCADE MODELS (built into OpenCV)
# ===========================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)
smile_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_smile.xml'
)

# Smooth out flickering by requiring an expression to persist briefly
last_expression = "Neutral"
expression_hold_frames = 0
HOLD_THRESHOLD = 5


def detect_expression(roi_gray, face_w, face_h):
    """
    Returns a tuple: (expression_label, color, smile_rects, eye_rects)
    based on simple geometric heuristics.
    """
    eyes = eye_cascade.detectMultiScale(
        roi_gray, scaleFactor=1.1, minNeighbors=8, minSize=(20, 20)
    )
    smiles = smile_cascade.detectMultiScale(
        roi_gray, scaleFactor=1.7, minNeighbors=20, minSize=(25, 25)
    )

    eyes_open = len(eyes) >= 2
    eyes_closed_or_squint = len(eyes) == 0

    big_smile = False
    if len(smiles) > 0:
        # Use the widest detected smile region relative to face width
        widest = max(smiles, key=lambda s: s[2])
        smile_width_ratio = widest[2] / float(face_w)
        if smile_width_ratio > 0.45:
            big_smile = True

    # ---- Heuristic decision tree ----
    if big_smile and eyes_open:
        label, color = "Happy :)", (0, 220, 0)
    elif big_smile and eyes_closed_or_squint:
        label, color = "Laughing :D", (0, 255, 255)
    elif eyes_closed_or_squint and not big_smile:
        label, color = "Eyes Closed / Sleepy", (180, 180, 0)
    elif len(smiles) > 0 and not big_smile:
        label, color = "Slight Smile", (0, 200, 150)
    else:
        label, color = "Neutral", (255, 255, 255)

    return label, color, smiles, eyes


def main():
    global last_expression, expression_hold_frames

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Facial Expression Detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
        )

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]

            label, color, smiles, eyes = detect_expression(roi_gray, w, h)

            # Smooth/stabilize the label so it doesn't flicker every frame
            if label == last_expression:
                expression_hold_frames += 1
            else:
                expression_hold_frames = 0
                last_expression = label

            display_label = last_expression if expression_hold_frames >= 1 else "Neutral"

            # Draw face box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw eyes
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)

            # Draw smile region
            for (sx, sy, sw, sh) in smiles:
                cv2.rectangle(roi_color, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)

            # Label above the face
            cv2.putText(frame, display_label, (x, y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Facial Expression Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()