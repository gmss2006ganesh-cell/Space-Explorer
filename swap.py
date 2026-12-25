"""
Real-Time Face Swap - Detect two faces and swap them live!
---------------------------------------------------------------------------
How it works (the actual technique, explained):
    1. MediaPipe's FaceLandmarker finds 478 precise points on each face
       (eyes, nose, mouth, jawline, eyebrows, etc.)
    2. We pick a smaller set of ~80 points that trace the face OUTLINE
       and key features, and run Delaunay triangulation on them - this
       breaks the face into a mesh of small triangles.
    3. For each triangle in Face A, we find the MATCHING triangle in
       Face B (same landmark indices), and warp Face A's triangle to
       fit exactly into Face B's triangle shape (affine transform).
    4. We do this for every triangle, rebuilding an entire warped face
       that has Face A's "texture" but Face B's "shape/position".
    5. cv2.seamlessClone() blends the warped face into the target so
       skin tones/lighting match smoothly instead of looking pasted on.
    6. We do this in BOTH directions at once - A's face goes onto B's
       head, and B's face goes onto A's head - true swap!

This is the real algorithm behind apps like Snapchat's face swap, just
simplified. It needs 2 faces visible in frame at once.

Install:
    pip install opencv-python mediapipe numpy

Run:
    python face_swap.py

Controls:
    - Get 2 faces in frame (you + a friend, or you + a photo on a screen!)
    - Press 's' to toggle the swap ON/OFF
    - Press 'q' to quit
"""

import os
import time
import traceback
import urllib.request

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ===========================================================
#  AUTO-DOWNLOAD THE FACE LANDMARKER MODEL (first run only)
# ===========================================================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model (one-time, ~4MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


# ===========================================================
#  FACE OUTLINE LANDMARK INDICES (subset of MediaPipe's 478 points)
#  These trace the jawline + eyebrows + nose + mouth + eyes, giving
#  us enough points for a solid triangulated mesh of the face.
# ===========================================================
FACE_OUTLINE_IDX = [
    # Jawline / face contour
    234, 127, 162, 21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    # Eyebrows
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Eyes
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    # Nose
    1, 4, 5, 195, 197, 6, 168, 8, 9,
    # Mouth
    61, 291, 39, 181, 0, 17, 84, 313, 14, 87, 178, 317, 402, 318, 324,
]
# Remove any duplicate indices while preserving order
seen = set()
FACE_OUTLINE_IDX = [i for i in FACE_OUTLINE_IDX if not (i in seen or seen.add(i))]


def get_landmark_points(face_landmarks, w, h):
    """Convert normalized MediaPipe landmarks to pixel (x, y) tuples for our chosen indices."""
    points = []
    for idx in FACE_OUTLINE_IDX:
        lm = face_landmarks[idx]
        points.append((int(lm.x * w), int(lm.y * h)))
    return points


def get_delaunay_triangles(points, img_shape):
    """
    Run Delaunay triangulation on a set of 2D points and return a list
    of triangles, each expressed as 3 INDICES into the points list
    (not raw coordinates) - so the same triangle structure can be reused
    for a different face's point set.
    """
    h, w = img_shape[:2]
    rect = (0, 0, w, h)
    subdiv = cv2.Subdiv2D(rect)
    for p in points:
        # Subdiv2D requires points strictly inside the rect
        clamped = (min(max(p[0], 0), w - 1), min(max(p[1], 0), h - 1))
        subdiv.insert(clamped)

    triangle_list = subdiv.getTriangleList()
    point_index_map = {p: i for i, p in enumerate(points)}

    triangles = []
    for t in triangle_list:
        pts = [(int(t[0]), int(t[1])), (int(t[2]), int(t[3])), (int(t[4]), int(t[5]))]
        # Find the index of each triangle vertex in our original points list
        idxs = []
        valid = True
        for pt in pts:
            # Find nearest original point (handles tiny floating rounding)
            best_idx = None
            best_dist = 1e9
            for orig_pt, i in point_index_map.items():
                d = (orig_pt[0] - pt[0]) ** 2 + (orig_pt[1] - pt[1]) ** 2
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            if best_dist > 4:  # too far from any known point, skip
                valid = False
                break
            idxs.append(best_idx)
        if valid and len(set(idxs)) == 3:
            triangles.append(tuple(idxs))

    return triangles


def warp_triangle(src_img, dst_img, src_tri, dst_tri):
    """
    Warp a single triangle from src_img to fit dst_tri's shape, and
    blend it into dst_img using a triangular mask (so only the triangle
    area is affected, not its full bounding box).
    """
    src_rect = cv2.boundingRect(np.float32([src_tri]))
    dst_rect = cv2.boundingRect(np.float32([dst_tri]))

    sx, sy, sw, sh = src_rect
    dx, dy, dw, dh = dst_rect
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        return

    src_tri_offset = [(p[0] - sx, p[1] - sy) for p in src_tri]
    dst_tri_offset = [(p[0] - dx, p[1] - dy) for p in dst_tri]

    src_crop = src_img[sy:sy + sh, sx:sx + sw]
    if src_crop.size == 0:
        return

    warp_mat = cv2.getAffineTransform(np.float32(src_tri_offset), np.float32(dst_tri_offset))
    warped = cv2.warpAffine(src_crop, warp_mat, (dw, dh), None,
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    mask = np.zeros((dh, dw, 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(dst_tri_offset), (1.0, 1.0, 1.0), 16, 0)

    dst_region = dst_img[dy:dy + dh, dx:dx + dw]
    if dst_region.shape[:2] != warped.shape[:2]:
        return
    dst_region[:] = dst_region * (1 - mask) + warped * mask


def swap_one_face(src_frame, src_points, dst_frame, dst_points, triangles):
    """
    Build a full warped version of src face shaped to fit dst face's
    landmarks, then seamlessly clone it onto dst_frame. Returns the
    new dst_frame with the face replaced.
    """
    warped_face = np.copy(dst_frame)

    for tri_idx in triangles:
        try:
            src_tri = [src_points[i] for i in tri_idx]
            dst_tri = [dst_points[i] for i in tri_idx]
            warp_triangle(src_frame, warped_face, src_tri, dst_tri)
        except Exception:
            continue  # skip a bad triangle rather than crashing the whole swap

    # Build a mask covering the destination face's convex hull for seamless cloning
    hull_points = cv2.convexHull(np.array(dst_points), returnPoints=True)
    mask = np.zeros(dst_frame.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull_points, 255)

    x, y, w, h = cv2.boundingRect(hull_points)
    center = (x + w // 2, y + h // 2)

    if w < 5 or h < 5:
        return dst_frame

    try:
        result = cv2.seamlessClone(warped_face, dst_frame, mask, center, cv2.NORMAL_CLONE)
        return result
    except Exception:
        return dst_frame


def main():
    ensure_model()

    base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=2,  # we need exactly 2 faces for a swap
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        return
    H, W = frame.shape[:2]

    swap_enabled = True
    start_time = time.time()
    last_timestamp_ms = -1

    print("Face Swap started! Get 2 faces in frame.")
    print("Press 's' to toggle swap, 'q' to quit.")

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

            output = frame.copy()
            num_faces = len(result.face_landmarks) if result.face_landmarks else 0

            if swap_enabled and num_faces >= 2:
                face_a_landmarks = result.face_landmarks[0]
                face_b_landmarks = result.face_landmarks[1]

                points_a = get_landmark_points(face_a_landmarks, W, H)
                points_b = get_landmark_points(face_b_landmarks, W, H)

                # Build triangulation once using face A's points as the
                # reference structure (both faces share the same point
                # COUNT and ORDER, so triangle index-triples apply to both)
                triangles = get_delaunay_triangles(points_a, frame.shape)

                if len(triangles) > 10:  # sanity check we got a real mesh
                    # Swap A's face onto B, and B's face onto A, using
                    # the ORIGINAL frame as the source each time so both
                    # swaps use clean, un-warped source pixels
                    temp = swap_one_face(frame, points_a, output, points_b, triangles)
                    output = swap_one_face(frame, points_b, temp, points_a, triangles)

            elif swap_enabled and num_faces < 2:
                cv2.putText(output, f"Need 2 faces (found {num_faces}) - get another face in frame!",
                            (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # HUD
            cv2.rectangle(output, (0, 0), (W, 60), (20, 20, 20), -1)
            status = "SWAP: ON" if swap_enabled else "SWAP: OFF"
            color = (0, 255, 0) if swap_enabled else (0, 0, 255)
            cv2.putText(output, status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(output, "S: Toggle swap | Q: Quit", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            cv2.imshow("Face Swap", output)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                swap_enabled = not swap_enabled

        except Exception:
            print("\n[ERROR] Something went wrong on this frame:")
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
        print("\n[FATAL ERROR] The program crashed:")
        traceback.print_exc()
    finally:
        print("\nPress Enter to close this window...")
        input()