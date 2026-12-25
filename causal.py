"""
Hand Detection using OpenCV (Skin Color + Contour Detection)
---------------------------------------------------------------
This version uses ONLY OpenCV + NumPy - no extra ML libraries needed.

How it works:
1. Capture frame from webcam
2. Convert to HSV color space
3. Create a mask for skin-color pixels
4. Find the largest contour (assumed to be the hand)
5. Find the convex hull and convexity defects (gaps between fingers)
6. Count fingers based on the number of defects

Install:
    pip install opencv-python numpy

Run:
    python hand_detect_opencv.py

Controls:
    - Press 'q' to quit
    - A window "Mask" shows what the program "sees" as skin
    - Adjust the HSV ranges below if detection is poor for your skin tone/lighting
"""

import cv2
import numpy as np

# ===========================================================
#  SKIN COLOR RANGE (HSV) - tweak these if detection is bad
# ===========================================================
LOWER_SKIN = np.array([0, 20, 70], dtype=np.uint8)
UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)


def count_fingers(contour, drawing_frame):
    """
    Count fingers using convex hull + convexity defects.
    Returns the estimated number of fingers (0-5).
    """
    hull = cv2.convexHull(contour, returnPoints=False)

    if len(hull) < 3:
        return 0

    defects = cv2.convexityDefects(contour, hull)
    if defects is None:
        return 0

    finger_count = 0

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        # Triangle sides
        a = np.linalg.norm(np.array(end) - np.array(start))
        b = np.linalg.norm(np.array(far) - np.array(start))
        c = np.linalg.norm(np.array(end) - np.array(far))

        # Angle at the "far" point using cosine rule
        if b * c == 0:
            continue
        angle = np.arccos((b ** 2 + c ** 2 - a ** 2) / (2 * b * c))

        # Only count defects with angle < 90 degrees and sufficient depth
        # (these correspond to the "valleys" between fingers)
        if angle <= np.pi / 2 and d > 10000:
            finger_count += 1
            cv2.circle(drawing_frame, far, 6, (0, 0, 255), -1)

    # Number of fingers up = number of valleys + 1 (if hand is open)
    # Cap between 0 and 5
    return min(finger_count + 1, 5) if finger_count > 0 else (1 if cv2.contourArea(contour) > 3000 else 0)


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Hand Detection started. Press 'q' to quit.")
    print("Place your hand inside the green rectangle.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror for natural movement
        h, w, _ = frame.shape

        # Define a Region of Interest (ROI) box where the hand should be
        roi_x1, roi_y1, roi_x2, roi_y2 = w // 2, 50, w - 50, h - 50
        cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 0), 2)

        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

        # ---- Skin segmentation ----
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)

        # Clean up the mask
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)

        # ---- Find contours ----
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Largest contour = hand
            max_contour = max(contours, key=cv2.contourArea)

            if cv2.contourArea(max_contour) > 2000:
                # Draw contour and convex hull on the ROI
                cv2.drawContours(roi, [max_contour], -1, (255, 0, 0), 2)
                hull_points = cv2.convexHull(max_contour)
                cv2.drawContours(roi, [hull_points], -1, (0, 255, 255), 2)

                fingers = count_fingers(max_contour, roi)

                # Display finger count
                cv2.putText(frame, f"Fingers: {fingers}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                # Display gesture name for common cases
                gesture = ""
                if fingers == 0:
                    gesture = "Fist"
                elif fingers == 1:
                    gesture = "Pointing"
                elif fingers == 2:
                    gesture = "Peace / Victory"
                elif fingers == 5:
                    gesture = "Open Hand"
                if gesture:
                    cv2.putText(frame, gesture, (20, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)

        # Show windows
        cv2.imshow("Hand Detection", frame)
        cv2.imshow("Mask", mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()