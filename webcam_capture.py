
import cv2
import mediapipe as mp
import time
import numpy as np
import threading

# -----------------------------
# CONFIGURATION
# -----------------------------

CAMERA_URL = "http://192.168.1.43:8080/video"
MODEL_PATH = "models/hand_landmarker.task"

MOVEMENT_THRESHOLD = 12

# Reduce inference resolution to improve performance
INFERENCE_WIDTH = 640

# Initial window dimensions
WINDOW_WIDTH = 900
WINDOW_HEIGHT = 600

# -----------------------------
# LATEST FRAME CAPTURE THREAD
# -----------------------------

class CameraStream:

    def __init__(self, url):

        self.cap = cv2.VideoCapture(url)

        # Request minimum buffering
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError("Could not connect to smartphone camera")

        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.running = True

        self.thread = threading.Thread(
            target=self.update,
            daemon=True
        )

        self.thread.start()

    def update(self):

        while self.running:

            ret, frame = self.cap.read()

            if not ret:
                time.sleep(0.005)
                continue

            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self):

        with self.lock:

            if self.frame is None:
                return None, self.frame_id

            return self.frame.copy(), self.frame_id

    def release(self):

        self.running = False
        self.cap.release()
        self.thread.join(timeout=1)


# -----------------------------
# MEDIAPIPE INITIALIZATION
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

previous_positions = {}


# -----------------------------
# MOVEMENT DETECTION
# -----------------------------

def detect_movement(previous, current):

    if previous is None:
        return "INITIALIZING"

    dx = current[0] - previous[0]
    dy = current[1] - previous[1]

    if abs(dx) < MOVEMENT_THRESHOLD and abs(dy) < MOVEMENT_THRESHOLD:
        return "STATIONARY"

    if abs(dx) > abs(dy):
        return "RIGHT" if dx > 0 else "LEFT"

    return "DOWN" if dy > 0 else "UP"


# -----------------------------
# DRAW HAND LANDMARKS
# -----------------------------

def draw_hand(frame, landmarks):

    h, w, _ = frame.shape

    points = []

    for landmark in landmarks:

        x = int(landmark.x * w)
        y = int(landmark.y * h)

        points.append((x, y))

    # Draw skeleton
    for start, end in CONNECTIONS:

        cv2.line(
            frame,
            points[start],
            points[end],
            (0, 255, 0),
            2
        )

    # Draw keypoints
    for point in points:

        cv2.circle(
            frame,
            point,
            4,
            (0, 0, 255),
            -1
        )

    # Palm center
    palm_indices = [0, 5, 9, 13, 17]

    center_x = int(
        np.mean([points[i][0] for i in palm_indices])
    )

    center_y = int(
        np.mean([points[i][1] for i in palm_indices])
    )

    center = (center_x, center_y)

    cv2.circle(
        frame,
        center,
        7,
        (255, 0, 255),
        -1
    )

    return center


# -----------------------------
# CAMERA INITIALIZATION
# -----------------------------

camera = CameraStream(CAMERA_URL)

window_name = "MediaPipe Hand Tracking"

cv2.namedWindow(
    window_name,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    window_name,
    WINDOW_WIDTH,
    WINDOW_HEIGHT
)


# -----------------------------
# FPS CALCULATION
# -----------------------------

fps = 0
frame_count = 0
fps_start = time.perf_counter()

last_frame_id = -1
last_timestamp = 0


# -----------------------------
# MAIN LOOP
# -----------------------------

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            frame, frame_id = camera.read()

            # Wait for a new frame
            if frame is None or frame_id == last_frame_id:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            last_frame_id = frame_id

            # -----------------------------
            # RESIZE FOR FASTER INFERENCE
            # -----------------------------

            h, w = frame.shape[:2]

            if w > INFERENCE_WIDTH:

                new_height = int(
                    h * INFERENCE_WIDTH / w
                )

                frame = cv2.resize(
                    frame,
                    (INFERENCE_WIDTH, new_height),
                    interpolation=cv2.INTER_AREA
                )

            # BGR -> RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Strictly increasing timestamps
            timestamp_ms = time.monotonic_ns() // 1_000_000

            timestamp_ms = max(
                timestamp_ms,
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            # MediaPipe inference
            results = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            current_seen = set()

            # -----------------------------
            # PROCESS HANDS
            # -----------------------------

            for i, hand_landmarks in enumerate(results.hand_landmarks):

                handedness = (
                    results.handedness[i][0].category_name
                )

                current_seen.add(handedness)

                center = draw_hand(
                    frame,
                    hand_landmarks
                )

                previous = previous_positions.get(
                    handedness
                )

                movement = detect_movement(
                    previous,
                    center
                )

                previous_positions[handedness] = center

                cv2.putText(
                    frame,
                    f"{handedness}: {movement}",
                    (center[0] + 15, center[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"X:{center[0]} Y:{center[1]}",
                    (center[0] + 15, center[1] + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1
                )

            # Remove lost hands
            for hand in list(previous_positions):

                if hand not in current_seen:
                    del previous_positions[hand]

            # -----------------------------
            # FPS
            # -----------------------------

            frame_count += 1

            elapsed = time.perf_counter() - fps_start

            if elapsed >= 1:

                fps = frame_count / elapsed

                frame_count = 0
                fps_start = time.perf_counter()

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display
            cv2.imshow(
                window_name,
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:

    camera.release()
    cv2.destroyAllWindows()
