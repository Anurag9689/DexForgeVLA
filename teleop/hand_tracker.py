"""
Vision hand tracking module wrapping MediaPipe HandLandmarker with:
- Low-latency asynchronous CameraStream (IP MJPEG/RTSP URL, USB webcam index, or video file).
- Deterministic SyntheticHandSource for offline unit/integration testing and dry runs.
- Right-handed anatomical palm frame extractor aligned to Shadow Hand rh_palm.
- Tilt-invariant 3D palm metric depth estimator (12x3 pinhole linear least-squares on rigid
  metacarpal world landmarks + optional SQPNP cross-check & residual fallback).
"""

import math
import time
import threading
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union, List
import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - fallback when running pure math tests without mp
    mp = None


# Rigid palm landmark indices: wrist (0), thumb CMC (1), MCPs (5, 9, 13, 17)
PALM_ANCHOR_INDICES = (0, 1, 5, 9, 13, 17)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _safe_normalize(vec: np.ndarray, fallback: List[float]) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not np.isfinite(norm):
        return np.asarray(fallback, dtype=np.float64)
    return vec / norm


def extract_palm_frame(world_landmarks: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """
    Constructs a right-handed orthonormal 3x3 rotation matrix R_cam_palm in SO(3)
    from MediaPipe's 3D world landmarks (21x3 in meters).

    Local palm axes match Shadow Hand `rh_palm`:
      +X: radial (toward thumb / index side for Right hand)
      +Y: dorsal (back of hand; -Y is palm face)
      +Z: distal (wrist toward middle knuckle)
    """
    pts = np.asarray(world_landmarks, dtype=np.float64)
    z_axis = _safe_normalize(pts[9] - pts[0], [0.0, -1.0, 0.0])

    # Pinky MCP (17) -> Index MCP (5) points toward thumb/radial side (+X on Right hand)
    x_raw = pts[5] - pts[17]
    sign = -1.0 if str(handedness).lower() == "left" else 1.0

    # z_axis x x_raw points toward dorsal (+Y) in MediaPipe camera optical frame
    y_axis = _safe_normalize(np.cross(z_axis, sign * x_raw), [0.0, 0.0, -1.0])
    x_axis = _safe_normalize(np.cross(y_axis, z_axis), [-1.0, 0.0, 0.0])

    rot = np.column_stack([x_axis, y_axis, z_axis])
    # Ensure exact det == +1 orthogonal matrix
    u, _, vt = np.linalg.svd(rot)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1.0
    return u @ vt


@dataclass
class TrackedHandPose:
    """Processed 3D+2D observation for one detected hand."""

    handedness: str
    timestamp_s: float
    landmarks_px: np.ndarray          # (21, 2) pixel coords in inference frame
    world_landmarks_m: np.ndarray     # (21, 3) MediaPipe world coords in meters
    palm_pos_cam_m: np.ndarray        # (3,) camera-frame 3D palm center (tx, ty, tz) in meters
    palm_rot_cam: np.ndarray          # (3, 3) R_cam_palm in SO(3)
    palm_center_px: Tuple[int, int]
    pinch_distance_m: float           # Euclidean world distance between thumb tip (4) & index tip (8)
    avg_curl_norm: float              # Mean normalized flexion in [0, 1] for clutch/fist detection
    pnp_reproj_err_px: float = 0.0


@dataclass
class TrackedHandsPacket:
    """Atomic snapshot published by HandTrackerWorker."""

    timestamp_s: float
    frame_id: int
    frame_bgr: Optional[np.ndarray]
    image_size: Tuple[int, int]       # (width, height)
    primary_hand: Optional[TrackedHandPose]
    clutch_hand: Optional[TrackedHandPose]
    fps: float = 0.0


class PalmPnPEstimator:
    """
    Recovers metric 3D camera-frame palm position (tx, ty, tz) in meters by pairing
    rigid metacarpal `hand_world_landmarks` with 2D projected `hand_landmarks` pixels.

    Uses closed-form 12x3 inhomogeneous pinhole least squares over the 6 rigid palm
    points [0, 1, 5, 9, 13, 17] so tilting the hand does NOT corrupt Z depth, with
    smooth clamped fallback if reprojection error spikes.
    """

    def __init__(self, fov_deg: float = 62.0, z_bounds: Tuple[float, float] = (0.18, 1.50)):
        self.fov_deg = float(fov_deg)
        self.z_min, self.z_max = float(z_bounds[0]), float(z_bounds[1])
        self._last_valid_z = 0.50

    def intrinsics(self, width: int, height: int) -> Tuple[float, float, float, float]:
        fx = (width * 0.5) / max(math.tan(math.radians(self.fov_deg) * 0.5), 1e-4)
        fy = fx
        cx = width * 0.5
        cy = height * 0.5
        return fx, fy, cx, cy

    def estimate_position(
        self,
        landmarks_px: np.ndarray,
        world_landmarks_m: np.ndarray,
        width: int,
        height: int,
    ) -> Tuple[np.ndarray, float]:
        fx, fy, cx, cy = self.intrinsics(width, height)

        idx = list(PALM_ANCHOR_INDICES)
        px = np.asarray(landmarks_px[idx], dtype=np.float64)
        w = np.asarray(world_landmarks_m[idx], dtype=np.float64)

        # Anchor model origin to the rigid metacarpal centroid so finger curl doesn't shift origin
        w_centered = w - np.mean(w, axis=0, keepdims=True)

        u_tilde = (px[:, 0] - cx) / fx
        v_tilde = (px[:, 1] - cy) / fy

        # Build 12x3 linear system:
        #   tx - u_tilde * tz = u_tilde * w_z - w_x
        #   ty - v_tilde * tz = v_tilde * w_z - w_y
        n = len(idx)
        A = np.zeros((2 * n, 3), dtype=np.float64)
        b = np.zeros((2 * n,), dtype=np.float64)

        A[:n, 0] = 1.0
        A[:n, 2] = -u_tilde
        b[:n] = u_tilde * w_centered[:, 2] - w_centered[:, 0]

        A[n:, 1] = 1.0
        A[n:, 2] = -v_tilde
        b[n:] = v_tilde * w_centered[:, 2] - w_centered[:, 1]

        t_est, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        tz = float(t_est[2])

        # Compute reprojection error in pixels to detect extreme occlusion / noise
        denom = np.maximum(tz + w_centered[:, 2], 0.08)
        u_pred = fx * (t_est[0] + w_centered[:, 0]) / denom + cx
        v_pred = fy * (t_est[1] + w_centered[:, 1]) / denom + cy
        reproj_err = float(np.mean(np.hypot(u_pred - px[:, 0], v_pred - px[:, 1])))

        if not np.isfinite(tz) or tz < self.z_min or tz > self.z_max or reproj_err > 18.0:
            # Graceful fallback: preserve optical ray with last smooth depth
            mean_u = float(np.mean(u_tilde))
            mean_v = float(np.mean(v_tilde))
            tz = float(np.clip(self._last_valid_z, self.z_min, self.z_max))
            t_est = np.array([mean_u * tz, mean_v * tz, tz], dtype=np.float64)
        else:
            self._last_valid_z = tz

        return t_est.astype(np.float64), reproj_err


def compute_hand_curl_norm(world_landmarks: np.ndarray) -> float:
    """Returns normalized average finger curl in [0, 1] for secondary-hand fist clutch detection."""
    pts = np.asarray(world_landmarks, dtype=np.float64)
    wrist = pts[0]
    palm_scale = max(float(np.linalg.norm(pts[9] - wrist)), 0.04)
    # Distance from wrist to fingertips (8, 12, 16, 20) shrinks cleanly on fist close
    tip_dists = [float(np.linalg.norm(pts[idx] - wrist)) / palm_scale for idx in (8, 12, 16, 20)]
    mean_ratio = float(np.mean(tip_dists))
    # ~2.05 when fully open, ~0.85 when closed fist
    return float(np.clip((2.00 - mean_ratio) / (2.00 - 0.90), 0.0, 1.0))


class CameraStream:
    """
    Non-blocking latest-frame capture thread for IP cameras (HTTP/MJPEG/RTSP)
    or local USB webcams, with automatic reconnect on stream drop.
    """

    def __init__(self, source: Union[str, int]):
        self.raw_source = source
        self.source: Union[str, int] = int(source) if str(source).isdigit() else str(source)
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")

        self.lock = threading.Lock()
        self.frame: Optional[np.ndarray] = None
        self.frame_id: int = 0
        self.running: bool = True

        self.thread = threading.Thread(target=self._update, name="TeleopCameraStream", daemon=True)
        self.thread.start()

    def _update(self) -> None:
        consecutive_failures = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_failures += 1
                time.sleep(0.01)
                if consecutive_failures >= 50:
                    # Attempt reconnect if IP stream momentarily interrupted
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.source)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    consecutive_failures = 0
                continue

            consecutive_failures = 0
            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self) -> Tuple[Optional[np.ndarray], int]:
        with self.lock:
            if self.frame is None:
                return None, self.frame_id
            return self.frame.copy(), self.frame_id

    def release(self) -> None:
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)
        try:
            self.cap.release()
        except Exception:
            pass


def make_synthetic_hand_landmarks(
    offset_cam_m: np.ndarray = np.zeros(3),
    curl_ratio: float = 0.0,
    thumb_oppose: float = 0.0,
    yaw_rad: float = 0.0,
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
    width: int = 640,
    height: int = 480,
    fov_deg: float = 62.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates kinematically valid 21x2 pixel + 21x3 metric world landmarks
    simulating an overhead right hand for unit testing and `--source synthetic` dry runs.
    """
    from scipy.spatial.transform import Rotation

    # Canonical Right hand in palm local coordinates (right-handed Shadow convention):
    # +X radial (thumb/index), +Y dorsal (toward overhead camera), +Z fingers forward
    local = np.zeros((21, 3), dtype=np.float64)
    local[0] = [0.0, 0.0, 0.0]

    # Finger chains: (mcp_idx, base_x, base_z, lengths)
    chains = [
        (5, +0.032, 0.095, [0.042, 0.025, 0.020]),   # Index
        (9, +0.010, 0.099, [0.045, 0.028, 0.022]),   # Middle
        (13, -0.012, 0.095, [0.042, 0.025, 0.020]),  # Ring
        (17, -0.033, 0.087, [0.034, 0.020, 0.018]),  # Little
    ]
    mcp_theta = curl_ratio * 1.15
    pip_theta = curl_ratio * 1.25
    dip_theta = curl_ratio * 0.90
    for base_idx, bx, bz, (l1, l2, l3) in chains:
        p0 = np.array([bx, 0.0, bz], dtype=np.float64)
        local[base_idx] = p0
        d1 = np.array([0.0, -math.sin(mcp_theta), math.cos(mcp_theta)])
        p1 = p0 + l1 * d1
        local[base_idx + 1] = p1
        a2 = mcp_theta + pip_theta
        p2 = p1 + l2 * np.array([0.0, -math.sin(a2), math.cos(a2)])
        local[base_idx + 2] = p2
        a3 = a2 + dip_theta
        p3 = p2 + l3 * np.array([0.0, -math.sin(a3), math.cos(a3)])
        local[base_idx + 3] = p3

    # Thumb chain (indices 1..4)
    local[1] = [0.028, -0.006, 0.028]
    opp_rad = -0.30 + 1.05 * thumb_oppose
    th_dir1 = _safe_normalize(
        np.array([math.cos(opp_rad), -0.05 - 0.75 * thumb_oppose, 0.65]),
        [1, 0, 1],
    )
    local[2] = local[1] + 0.038 * th_dir1
    th_dir2 = _safe_normalize(
        th_dir1 + curl_ratio * np.array([-0.55, -0.55, 0.15]) + thumb_oppose * np.array([-0.2, -0.3, 0.0]),
        [0, -1, 1],
    )
    local[3] = local[2] + 0.032 * th_dir2
    th_dir3 = _safe_normalize(
        th_dir2 + curl_ratio * np.array([-0.65, -0.45, 0.0]),
        [0, -1, 0],
    )
    local[4] = local[3] + 0.026 * th_dir3

    # Base overhead camera orientation: fingers point top (-y_cam), +X thumb is left (-x_cam), dorsal OUT (-z_cam)
    r_base_overhead = np.array([
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)
    r_delta = Rotation.from_euler("ZYX", [yaw_rad, pitch_rad, roll_rad]).as_matrix()
    r_cam_palm = r_delta @ r_base_overhead

    cam_pts = (local @ r_cam_palm.T) + np.array([0.0, 0.0, 0.50]) + np.asarray(offset_cam_m, dtype=np.float64)
    # Center world_landmarks near origin just like MediaPipe does
    world_m = (local @ r_cam_palm.T) - np.mean(local @ r_cam_palm.T, axis=0, keepdims=True)

    # Pinhole project to pixel coordinates
    fx = (width * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    cx, cy = width * 0.5, height * 0.5
    u = fx * (cam_pts[:, 0] / cam_pts[:, 2]) + cx
    v = fx * (cam_pts[:, 1] / cam_pts[:, 2]) + cy
    px = np.column_stack([u, v])
    return px, world_m


class SyntheticHandSource:
    """Generates smooth periodic hand trajectories when testing with `--source synthetic`."""

    def __init__(self, width: int = 640, height: int = 480, fov_deg: float = 62.0):
        self.width = width
        self.height = height
        self.fov_deg = fov_deg
        self.t0 = time.monotonic()
        self.pnp = PalmPnPEstimator(fov_deg=fov_deg)
        self.lock = threading.Lock()
        self._frame_id = 0

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def get_latest(self) -> TrackedHandsPacket:
        t = time.monotonic() - self.t0
        phase = t * 1.2
        dx = 0.06 * math.sin(phase)
        dy = 0.05 * math.cos(phase * 0.7)
        dz = 0.04 * math.sin(phase * 0.5)
        curl = 0.5 - 0.5 * math.cos(phase * 0.8)
        px, world_m = make_synthetic_hand_landmarks(
            offset_cam_m=np.array([dx, dy, dz]),
            curl_ratio=curl,
            thumb_oppose=curl,
            yaw_rad=0.25 * math.sin(phase * 0.4),
            width=self.width,
            height=self.height,
            fov_deg=self.fov_deg,
        )
        t_est, reproj = self.pnp.estimate_position(px, world_m, self.width, self.height)
        r_cam = extract_palm_frame(world_m, "Right")
        pinch = float(np.linalg.norm(world_m[4] - world_m[8]))

        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:, :] = (28, 32, 38)
        pts_int = [(int(round(p[0])), int(round(p[1]))) for p in px]
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, pts_int[a], pts_int[b], (0, 220, 120), 2)
        for p in pts_int:
            cv2.circle(canvas, p, 4, (50, 90, 255), -1)

        palm_c = tuple(np.mean(px[list(PALM_ANCHOR_INDICES)], axis=0).astype(int).tolist())
        self._frame_id += 1
        pose = TrackedHandPose(
            handedness="Right",
            timestamp_s=time.monotonic(),
            landmarks_px=px,
            world_landmarks_m=world_m,
            palm_pos_cam_m=t_est,
            palm_rot_cam=r_cam,
            palm_center_px=(int(palm_c[0]), int(palm_c[1])),
            pinch_distance_m=pinch,
            avg_curl_norm=curl,
            pnp_reproj_err_px=reproj,
        )
        return TrackedHandsPacket(
            timestamp_s=time.monotonic(),
            frame_id=self._frame_id,
            frame_bgr=canvas,
            image_size=(self.width, self.height),
            primary_hand=pose,
            clutch_hand=None,
            fps=30.0,
        )


class HandTrackerWorker:
    """
    Asynchronous MediaPipe HandLandmarker worker consuming latest frames from CameraStream
    and publishing atomic TrackedHandsPacket snapshots.
    """

    def __init__(
        self,
        camera_source: Union[str, int],
        model_path: str = "models/hand_landmarker.task",
        primary_hand: str = "Right",
        clutch_hand: str = "Left",
        inference_width: int = 640,
        fov_deg: float = 62.0,
    ):
        if mp is None:
            raise ImportError("mediapipe package is required for live camera tracking.")

        self.camera = CameraStream(camera_source)
        self.model_path = model_path
        self.primary_hand = primary_hand
        self.clutch_hand = clutch_hand
        self.inference_width = int(inference_width)
        self.pnp = PalmPnPEstimator(fov_deg=fov_deg)

        self._lock = threading.Lock()
        self._latest_packet = TrackedHandsPacket(
            timestamp_s=0.0,
            frame_id=0,
            frame_bgr=None,
            image_size=(640, 480),
            primary_hand=None,
            clutch_hand=None,
            fps=0.0,
        )
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="TeleopHandTracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.camera.release()

    def get_latest(self) -> TrackedHandsPacket:
        with self._lock:
            pkt = self._latest_packet
            return TrackedHandsPacket(
                timestamp_s=pkt.timestamp_s,
                frame_id=pkt.frame_id,
                frame_bgr=None if pkt.frame_bgr is None else pkt.frame_bgr.copy(),
                image_size=pkt.image_size,
                primary_hand=pkt.primary_hand,
                clutch_hand=pkt.clutch_hand,
                fps=pkt.fps,
            )

    def _build_hand_pose(
        self,
        handedness: str,
        hand_lm,
        world_lm,
        width: int,
        height: int,
        ts_s: float,
    ) -> TrackedHandPose:
        px = np.array([[lm.x * width, lm.y * height] for lm in hand_lm], dtype=np.float64)
        world_m = np.array([[lm.x, lm.y, lm.z] for lm in world_lm], dtype=np.float64)
        palm_pos_cam, reproj_err = self.pnp.estimate_position(px, world_m, width, height)
        palm_rot_cam = extract_palm_frame(world_m, handedness=handedness)

        palm_c = np.mean(px[list((0, 5, 9, 13, 17))], axis=0)
        pinch_dist = float(np.linalg.norm(world_m[4] - world_m[8]))
        curl_norm = compute_hand_curl_norm(world_m)

        return TrackedHandPose(
            handedness=handedness,
            timestamp_s=ts_s,
            landmarks_px=px,
            world_landmarks_m=world_m,
            palm_pos_cam_m=palm_pos_cam,
            palm_rot_cam=palm_rot_cam,
            palm_center_px=(int(round(palm_c[0])), int(round(palm_c[1]))),
            pinch_distance_m=pinch_dist,
            avg_curl_norm=curl_norm,
            pnp_reproj_err_px=reproj_err,
        )

    def _run(self) -> None:
        base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        last_frame_id = -1
        last_ts_ms = 0
        fps = 0.0
        frame_count = 0
        fps_start = time.perf_counter()

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while self._running:
                frame, frame_id = self.camera.read()
                if frame is None or frame_id == last_frame_id:
                    time.sleep(0.002)
                    continue
                last_frame_id = frame_id

                h, w = frame.shape[:2]
                if w > self.inference_width:
                    new_h = int(round(h * self.inference_width / float(w)))
                    frame = cv2.resize(frame, (self.inference_width, new_h), interpolation=cv2.INTER_AREA)
                    h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                ts_ms = max(time.monotonic_ns() // 1_000_000, last_ts_ms + 1)
                last_ts_ms = ts_ms
                now_s = time.monotonic()

                results = landmarker.detect_for_video(mp_img, ts_ms)

                primary_pose: Optional[TrackedHandPose] = None
                clutch_pose: Optional[TrackedHandPose] = None

                world_list = getattr(results, "hand_world_landmarks", None) or []
                for i, lm in enumerate(results.hand_landmarks):
                    handedness = results.handedness[i][0].category_name
                    wlm = world_list[i] if i < len(world_list) else lm
                    pose = self._build_hand_pose(handedness, lm, wlm, w, h, now_s)

                    # Draw skeleton overlay on preview frame
                    color = (0, 235, 110) if handedness.lower() == self.primary_hand.lower() else (255, 190, 40)
                    pts_int = [(int(round(p[0])), int(round(p[1]))) for p in pose.landmarks_px]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, pts_int[a], pts_int[b], color, 2)
                    for pt in pts_int:
                        cv2.circle(frame, pt, 3, (0, 60, 255), -1)
                    cv2.circle(frame, pose.palm_center_px, 6, (255, 0, 255), -1)

                    if handedness.lower() == self.primary_hand.lower() and primary_pose is None:
                        primary_pose = pose
                    elif handedness.lower() == self.clutch_hand.lower() and clutch_pose is None:
                        clutch_pose = pose

                # Fallback: if only 1 hand is visible and handedness flipped momentarily at edge, still avoid empty drop?
                # No — keep strict primary_hand identity so clutch hand never hijacks arm control!

                frame_count += 1
                elapsed = time.perf_counter() - fps_start
                if elapsed >= 0.5:
                    fps = frame_count / elapsed
                    frame_count = 0
                    fps_start = time.perf_counter()

                pkt = TrackedHandsPacket(
                    timestamp_s=now_s,
                    frame_id=frame_id,
                    frame_bgr=frame,
                    image_size=(w, h),
                    primary_hand=primary_pose,
                    clutch_hand=clutch_pose,
                    fps=fps,
                )
                with self._lock:
                    self._latest_packet = pkt
