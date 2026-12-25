import cv2
import numpy as np
import random
import math
import time

class Particle:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.reset()

    def reset(self):
        self.x = random.uniform(0, self.w)
        self.y = random.uniform(0, self.h)
        self.vx = random.uniform(-0.6, 0.6)
        self.vy = random.uniform(-0.6, 0.6)
        self.life = random.uniform(0.6, 1.0)
        self.decay = random.uniform(0.002, 0.007)
        self.size = random.randint(1, 3)
        hue = random.randint(140, 230)
        px = np.uint8([[[hue, 230, 255]]])
        bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0][0]
        self.color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

    def update(self, cx, cy, mode):
        if cx is not None:
            dx = cx - self.x
            dy = cy - self.y
            dist = math.hypot(dx, dy) + 1.0
            strength = min(4000 / (dist * dist), 5.0)
            if mode == "attract":
                self.vx += dx / dist * strength * 0.09
                self.vy += dy / dist * strength * 0.09
            elif mode == "repel":
                self.vx -= dx / dist * strength * 0.13
                self.vy -= dy / dist * strength * 0.13
            elif mode == "explode" and dist < 150:
                self.vx -= dx / dist * 10
                self.vy -= dy / dist * 10
        self.vx *= 0.95
        self.vy *= 0.95
        self.vx += random.uniform(-0.15, 0.15)
        self.vy += random.uniform(-0.15, 0.15)
        self.x += self.vx
        self.y += self.vy
        self.life -= self.decay
        if self.life <= 0 or not (0 <= self.x < self.w) or not (0 <= self.y < self.h):
            self.reset()

    def draw(self, canvas):
        a = max(0.0, self.life)
        c = (int(self.color[0]*a), int(self.color[1]*a), int(self.color[2]*a))
        cv2.circle(canvas, (int(self.x), int(self.y)), self.size, c, -1)

class HandTracker:
    def __init__(self):
        self.prev_cx = None
        self.prev_cy = None
        self.prev_time = time.time()

    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, 20, 70], np.uint8)
        upper1 = np.array([20, 255, 255], np.uint8)
        lower2 = np.array([170, 20, 70], np.uint8)
        upper2 = np.array([180, 255, 255], np.uint8)
        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
        mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None, 0, False
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < 3000:
            return None, None, 0, False
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return None, None, 0, False
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1)
        is_open = solidity < 0.80
        return cx, cy, area, is_open

    def get_mode(self, cx, cy, area, is_open):
        mode = "idle"
        now = time.time()
        dt = now - self.prev_time + 0.001
        if cx is not None:
            if self.prev_cx is not None:
                speed = math.hypot(cx - self.prev_cx, cy - self.prev_cy) / dt
                if speed > 400:
                    mode = "explode"
                elif is_open:
                    mode = "attract"
                else:
                    mode = "repel"
            else:
                mode = "attract" if is_open else "repel"
            self.prev_cx, self.prev_cy = cx, cy
            self.prev_time = now
        return mode

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ret, frame = cap.read()
    if not ret:
        print("Cannot open webcam.")
        return
    H, W = frame.shape[:2]
    particles = [Particle(W, H) for _ in range(900)]
    tracker = HandTracker()
    mode_colors = {
        "attract": (0, 255, 180),
        "repel":   (60, 120, 255),
        "explode": (0, 60, 255),
        "idle":    (120, 120, 160),
    }
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        cx, cy, area, is_open = tracker.detect(frame)
        mode = tracker.get_mode(cx, cy, area, is_open)
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        if cx is not None:
            gc = mode_colors[mode]
            cv2.circle(canvas, (cx, cy), 35, gc, 2)
            cv2.circle(canvas, (cx, cy), 12, gc, -1)
        for p in particles:
            p.update(cx, cy, mode)
            p.draw(canvas)
        blur = cv2.GaussianBlur(canvas, (15, 15), 0)
        canvas = cv2.addWeighted(canvas, 1.0, blur, 0.45, 0)
        mc = mode_colors[mode]
        cv2.putText(canvas, f"MODE: {mode.upper()}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, mc, 2, cv2.LINE_AA)
        cv2.putText(canvas, "open=attract | fist=repel | swipe=explode | Q=quit",
                    (20, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (80, 80, 160), 1, cv2.LINE_AA)
        cv2.imshow("Hologram", canvas)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()