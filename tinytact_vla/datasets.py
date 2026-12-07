"""
Unified Data Loaders for TinyTactVLA:
  1. MuJoCoTactile25DDataset: Loads 25-DoF + 28-zone tactile HDF5 episodes from
     `self_awareness_collector.py` and `teleop_control.py`.
  2. LocalVideoClipDataset: Fast PyAV (`av`) reader for online human hand/arm videos
     (.mp4/.webm/.avi from YouTube, Something-Something v2, HOI4D, Ego4D).
  3. OXEVideoStreamingDataset: Colab-ready Open X-Embodiment streaming adapter
     (BridgeData V2 / Fractal / TacoPlay via RLDS / HuggingFace datasets).
  4. SyntheticVideoClipDataset: Zero-download moving-object triplet generator for
     offline RTX 3050 PoC & automated CI tests.
  5. MixedCoTrainingDataset: Stage 2 co-training wrapper mixing 80% external videos
     with 20% MuJoCo episodes to align the shared FSQ latent action space.
"""

import glob
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from tinytact_vla.encoders import crop_center_fovea_numpy


def _resize_chw_float(img_hwc: np.ndarray, size_hw: Union[int, Tuple[int, int]]) -> torch.Tensor:
    if isinstance(size_hw, (tuple, list)):
        th, tw = int(size_hw[0]), int(size_hw[1])
    else:
        th, tw = int(size_hw), int(size_hw)
    if img_hwc.shape[0] != th or img_hwc.shape[1] != tw:
        img_hwc = cv2.resize(img_hwc, (tw, th), interpolation=cv2.INTER_AREA)
    arr = np.ascontiguousarray(img_hwc.transpose(2, 0, 1))
    return torch.from_numpy(arr).float().div_(255.0)


def _decode_obs_rgb(obs: h5py.Group, raw_key: str, jpeg_key: str, t: int) -> np.ndarray:
    if jpeg_key in obs:
        buf = np.asarray(obs[jpeg_key][t], dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode JPEG frame {t} from '{jpeg_key}'")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.asarray(obs[raw_key][t], dtype=np.uint8)


class MuJoCoTactile25DDataset(Dataset):
    """
    Loads HDF5 episodes from `studio_vla_collector.py` (28-DoF JPEG-95),
    `multitask_demo_collector.py`, `self_awareness_collector.py`, or `teleop_control.py`.
    Supports dual-scale HD head (`224x392`) + center fovea (`224x224`) + wrist (`224x224`),
    28-DoF or 25-DoF state/actions, tactile distillation, and gaze labels.
    """

    def __init__(
        self,
        data_dirs: Sequence[str],
        img_size: int = 224,
        action_horizon: int = 16,
        lam_stride: int = 4,
        head_global_size: Optional[Tuple[int, int]] = None,
        fovea_crop_ratio: float = 0.5,
        action_dim: int = 25,
    ):
        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]
        self.img_size = int(img_size)
        self.head_global_size = (
            (int(head_global_size[0]), int(head_global_size[1]))
            if head_global_size is not None
            else (self.img_size, self.img_size)
        )
        self.fovea_crop_ratio = float(fovea_crop_ratio)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.lam_stride = max(1, int(lam_stride))

        self.episode_files: List[str] = []
        self.index_map: List[Tuple[int, int]] = []  # (ep_idx, timestep)
        self.ep_lengths: List[int] = []
        self.ep_tasks: List[str] = []

        for d in data_dirs:
            if not d or not os.path.isdir(d):
                continue
            for fpath in sorted(glob.glob(os.path.join(d, "episode_*.h5"))):
                try:
                    with h5py.File(fpath, "r") as f:
                        obs_g = f["observations"]
                        if "head_rgb_jpeg" in obs_g:
                            n = int(obs_g["head_rgb_jpeg"].shape[0])
                        else:
                            n = int(obs_g["head_rgb"].shape[0])
                        if n < self.lam_stride + 2:
                            continue
                        task = str(
                            f.attrs.get(
                                "task_text",
                                f"manipulate {f.attrs.get('target_name', 'object')}",
                            )
                        )
                    ep_idx = len(self.episode_files)
                    self.episode_files.append(fpath)
                    self.ep_lengths.append(n)
                    self.ep_tasks.append(task)
                    for t in range(0, n - self.lam_stride):
                        self.index_map.append((ep_idx, t))
                except Exception:
                    continue

    def __len__(self) -> int:
        return len(self.index_map)

    @staticmethod
    def _fit_dim(arr: np.ndarray, target_dim: int) -> np.ndarray:
        if arr.shape[-1] == target_dim:
            return arr.astype(np.float32)
        if arr.shape[-1] > target_dim:
            return arr[..., :target_dim].astype(np.float32)
        out = np.zeros((*arr.shape[:-1], target_dim), dtype=np.float32)
        out[..., : arr.shape[-1]] = arr
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_idx, t = self.index_map[idx]
        fpath = self.episode_files[ep_idx]
        n = self.ep_lengths[ep_idx]
        t_prev = max(0, t - 1)
        t_next = min(n - 1, t + self.lam_stride)

        with h5py.File(fpath, "r") as f:
            obs = f["observations"]
            act = f["actions"]

            raw_prev = _decode_obs_rgb(obs, "head_rgb", "head_rgb_jpeg", t_prev)
            raw_curr = _decode_obs_rgb(obs, "head_rgb", "head_rgb_jpeg", t)
            raw_next = _decode_obs_rgb(obs, "head_rgb", "head_rgb_jpeg", t_next)
            raw_wrist = _decode_obs_rgb(obs, "wrist_rgb", "wrist_rgb_jpeg", t)

            rgb_prev = _resize_chw_float(raw_prev, self.head_global_size)
            rgb_curr = _resize_chw_float(raw_curr, self.head_global_size)
            rgb_next = _resize_chw_float(raw_next, self.head_global_size)
            fovea_curr = _resize_chw_float(
                crop_center_fovea_numpy(raw_curr, crop_ratio=self.fovea_crop_ratio, out_size=self.img_size),
                self.img_size,
            )
            wrist_curr = _resize_chw_float(raw_wrist, self.img_size)

            if "qpos_28d" in obs:
                q_curr_full = np.asarray(obs["qpos_28d"][t], dtype=np.float32)
                q_next_full = np.asarray(obs["qpos_28d"][t_next], dtype=np.float32)
                hq_curr = np.asarray(obs["head_qpos_3d"][t], dtype=np.float32) if "head_qpos_3d" in obs else q_curr_full[25:28]
                hq_next = np.asarray(obs["head_qpos_3d"][t_next], dtype=np.float32) if "head_qpos_3d" in obs else q_next_full[25:28]
                has_head_delta = True
            elif "qpos_25d" in obs:
                q_curr_full = np.asarray(obs["qpos_25d"][t], dtype=np.float32)
                q_next_full = np.asarray(obs["qpos_25d"][t_next], dtype=np.float32)
                if "head_qpos_3d" in obs:
                    hq_curr = np.asarray(obs["head_qpos_3d"][t], dtype=np.float32)
                    hq_next = np.asarray(obs["head_qpos_3d"][t_next], dtype=np.float32)
                    q_curr_full = np.concatenate([q_curr_full, hq_curr])
                    q_next_full = np.concatenate([q_next_full, hq_next])
                    has_head_delta = True
                else:
                    hq_curr = np.zeros(3, dtype=np.float32)
                    hq_next = np.zeros(3, dtype=np.float32)
                    has_head_delta = False
            else:
                q_curr_full = np.concatenate([obs["arm_qpos"][t], obs["hand_action_18d"][t]]).astype(np.float32)
                q_next_full = np.concatenate([obs["arm_qpos"][t_next], obs["hand_action_18d"][t_next]]).astype(np.float32)
                if "head_qpos" in obs:
                    hq_curr = np.asarray(obs["head_qpos"][t], dtype=np.float32)
                    hq_next = np.asarray(obs["head_qpos"][t_next], dtype=np.float32)
                    q_curr_full = np.concatenate([q_curr_full, hq_curr])
                    q_next_full = np.concatenate([q_next_full, hq_next])
                    has_head_delta = True
                else:
                    hq_curr = np.zeros(3, dtype=np.float32)
                    hq_next = np.zeros(3, dtype=np.float32)
                    has_head_delta = False

            head_delta_3d = (hq_next - hq_curr).astype(np.float32)
            q_curr = self._fit_dim(q_curr_full, self.action_dim)
            q_next = self._fit_dim(q_next_full, self.action_dim)
            q_curr_28 = self._fit_dim(q_curr_full, 28)

            if "action_28d" in act:
                full_act = act["action_28d"]
            elif "commanded_action_28d" in act:
                full_act = act["commanded_action_28d"]
            elif "action_25d" in act:
                full_act = act["action_25d"]
            elif "commanded_action_25d" in act:
                full_act = act["commanded_action_25d"]
            else:
                full_act = None

            chunk = np.zeros((self.action_horizon, self.action_dim), dtype=np.float32)
            chunk_28 = np.zeros((self.action_horizon, 28), dtype=np.float32)
            for h in range(self.action_horizon):
                idx_h = min(t + h, n - 1)
                if full_act is not None:
                    a_row = np.asarray(full_act[idx_h], dtype=np.float32)
                else:
                    a_row = np.concatenate([act["commanded_arm_qpos"][idx_h], obs["hand_action_18d"][idx_h]])
                chunk[h] = self._fit_dim(a_row, self.action_dim)
                chunk_28[h] = self._fit_dim(a_row, 28)

            if "tactile_zones" in obs:
                tac_curr = np.asarray(obs["tactile_zones"][t], dtype=np.float32)
                tac_next = np.asarray(obs["tactile_zones"][t_next], dtype=np.float32)
                ext_wrench = np.asarray(obs["hand_ext_wrench"][t], dtype=np.float32)
                arm_torques = np.asarray(obs["arm_torques"][t], dtype=np.float32)
                sc_curr = np.asarray(obs["self_collision"][t], dtype=np.float32)[:3]
                sc_next = np.asarray(obs["self_collision"][t_next], dtype=np.float32)[:3]
            else:
                tac_curr = np.zeros((28, 7), dtype=np.float32)
                tac_next = np.zeros((28, 7), dtype=np.float32)
                if "tactile_forces" in obs:
                    tac_curr[:5, 3] = np.asarray(obs["tactile_forces"][t], dtype=np.float32)
                    tac_next[:5, 3] = np.asarray(obs["tactile_forces"][t_next], dtype=np.float32)
                ext_wrench = np.zeros(6, dtype=np.float32)
                arm_torques = np.zeros(7, dtype=np.float32)
                sc_curr = np.zeros(3, dtype=np.float32)
                sc_next = np.zeros(3, dtype=np.float32)

            if "hand_uv_norm" in obs:
                hand_uv = np.asarray(obs["hand_uv_norm"][t], dtype=np.float32)
                obj_uv = np.asarray(obs["obj_uv_norm"][t], dtype=np.float32) if "obj_uv_norm" in obs else np.array([0.5, 0.5], dtype=np.float32)
                gaze_vis = np.asarray(obs["gaze_visibility"][t], dtype=np.float32) if "gaze_visibility" in obs else np.ones(2, dtype=np.float32)
                has_gaze_labels = True
            else:
                hand_uv = np.array([0.5, 0.5], dtype=np.float32)
                obj_uv = np.array([0.5, 0.5], dtype=np.float32)
                gaze_vis = np.zeros(2, dtype=np.float32)
                has_gaze_labels = False

        return {
            "rgb_prev": rgb_prev,
            "rgb_curr": rgb_curr,
            "rgb_next": rgb_next,
            "head_fovea_rgb": fovea_curr,
            "wrist_rgb": wrist_curr,
            "task_text": self.ep_tasks[ep_idx],
            "qpos_25d": torch.from_numpy(q_curr),
            "qpos_next_25d": torch.from_numpy(q_next),
            "action_chunk_25d": torch.from_numpy(chunk),
            "qpos_28d": torch.from_numpy(q_curr_28),
            "action_chunk_28d": torch.from_numpy(chunk_28),
            "head_qpos_3d": torch.from_numpy(hq_curr.astype(np.float32)),
            "head_delta_3d": torch.from_numpy(head_delta_3d),
            "has_head_delta": torch.tensor(has_head_delta, dtype=torch.bool),
            "hand_uv_norm": torch.from_numpy(hand_uv),
            "obj_uv_norm": torch.from_numpy(obj_uv),
            "gaze_visibility": torch.from_numpy(gaze_vis),
            "has_gaze_labels": torch.tensor(has_gaze_labels, dtype=torch.bool),
            "tactile_zones": torch.from_numpy(tac_curr),
            "tactile_next": torch.from_numpy(tac_next),
            "hand_ext_wrench": torch.from_numpy(ext_wrench),
            "arm_torques": torch.from_numpy(arm_torques),
            "self_collision": torch.from_numpy(sc_curr),
            "self_collision_next": torch.from_numpy(sc_next),
            "is_mujoco": torch.tensor(1, dtype=torch.bool),
        }


class MuJoCoTactile28DDataset(MuJoCoTactile25DDataset):
    """28-DoF Active-Head HD default dataset loader (`head_global_size=(224, 392)`, `action_dim=28`)."""

    def __init__(
        self,
        data_dirs: Sequence[str],
        img_size: int = 224,
        action_horizon: int = 16,
        lam_stride: int = 4,
        head_global_size: Tuple[int, int] = (224, 392),
        fovea_crop_ratio: float = 0.5,
        action_dim: int = 28,
    ):
        super().__init__(
            data_dirs=data_dirs,
            img_size=img_size,
            action_horizon=action_horizon,
            lam_stride=lam_stride,
            head_global_size=head_global_size,
            fovea_crop_ratio=fovea_crop_ratio,
            action_dim=action_dim,
        )


class LocalVideoClipDataset(Dataset):
    """
    PyAV (`av`) video triplet reader for online human hand/arm videos (.mp4/.webm/.avi).
    Supports optional `captions.json` mapping filename -> task instruction string.
    """

    VIDEO_EXTS = (".mp4", ".webm", ".avi", ".mkv", ".mov")

    def __init__(
        self,
        video_dir: str,
        img_size: int = 224,
        lam_stride: int = 6,
        clips_per_video: int = 8,
        captions_json: Optional[str] = None,
    ):
        self.img_size = int(img_size)
        self.lam_stride = max(1, int(lam_stride))
        self.clips_per_video = max(1, int(clips_per_video))

        self.video_paths: List[str] = []
        if video_dir and os.path.isdir(video_dir):
            for root, _, files in os.walk(video_dir):
                for fn in sorted(files):
                    if fn.lower().endswith(self.VIDEO_EXTS):
                        self.video_paths.append(os.path.join(root, fn))

        self.captions: Dict[str, str] = {}
        if captions_json and os.path.exists(captions_json):
            with open(captions_json, "r", encoding="utf-8") as f:
                self.captions = json.load(f)

    def __len__(self) -> int:
        return len(self.video_paths) * self.clips_per_video

    def _decode_triplet(self, path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        import av

        frames: List[np.ndarray] = []
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) >= 180:
                    break
        if len(frames) < 3:
            blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            return blank, blank, blank

        max_t = max(1, len(frames) - self.lam_stride - 1)
        t = int(np.random.randint(1, max_t + 1)) if max_t > 1 else 1
        t_prev = max(0, t - 1)
        t_next = min(len(frames) - 1, t + self.lam_stride)
        return frames[t_prev], frames[t], frames[t_next]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        vpath = self.video_paths[idx % len(self.video_paths)]
        f_prev, f_curr, f_next = self._decode_triplet(vpath)
        fname = os.path.basename(vpath)
        caption = self.captions.get(fname, os.path.splitext(fname)[0].replace("_", " "))
        return {
            "rgb_prev": _resize_chw_float(f_prev, self.img_size),
            "rgb_curr": _resize_chw_float(f_curr, self.img_size),
            "rgb_next": _resize_chw_float(f_next, self.img_size),
            "task_text": caption,
            "qpos_25d": torch.zeros(25, dtype=torch.float32),
            "qpos_next_25d": torch.zeros(25, dtype=torch.float32),
            "tactile_next": torch.zeros((28, 7), dtype=torch.float32),
            "self_collision_next": torch.zeros(3, dtype=torch.float32),
            "is_mujoco": torch.tensor(0, dtype=torch.bool),
        }


class SyntheticVideoClipDataset(Dataset):
    """
    Zero-download moving hand/object RGB triplet dataset for offline local RTX 3050 PoC
    and unit tests verifying Stage 2 FSQ-LAM + V-JEPA world-model convergence.
    """

    def __init__(self, num_samples: int = 256, img_size: int = 224, seed: int = 7):
        self.num_samples = int(num_samples)
        self.img_size = int(img_size)
        self.seed = int(seed)
        self.verbs = [
            "pick up the blue cylinder",
            "push the red box right",
            "grasp and lift the object",
            "move hand left over tabletop",
        ]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx)
        s = self.img_size
        bg_val = int(rng.integers(35, 70))
        x0, y0 = int(rng.integers(45, s - 45)), int(rng.integers(45, s - 45))
        dx, dy = int(rng.integers(-22, 23)), int(rng.integers(-22, 23))
        color = tuple(int(c) for c in rng.integers(90, 245, size=3))
        radius = int(rng.integers(14, 26))

        imgs = []
        for step in (-1, 0, 1):
            canvas = np.full((s, s, 3), bg_val, dtype=np.uint8)
            cx = int(np.clip(x0 + step * dx, radius + 2, s - radius - 2))
            cy = int(np.clip(y0 + step * dy, radius + 2, s - radius - 2))
            cv2.circle(canvas, (cx, cy), radius, color, -1)
            # Draw a moving "hand" marker approaching the object
            hx = int(np.clip(cx - 28 + step * 10, 12, s - 12))
            hy = int(np.clip(cy + 22 - step * 8, 12, s - 12))
            cv2.rectangle(canvas, (hx - 10, hy - 10), (hx + 10, hy + 10), (220, 180, 150), -1)
            imgs.append(_resize_chw_float(canvas, s))

        return {
            "rgb_prev": imgs[0],
            "rgb_curr": imgs[1],
            "rgb_next": imgs[2],
            "task_text": self.verbs[idx % len(self.verbs)],
            "qpos_25d": torch.zeros(25, dtype=torch.float32),
            "qpos_next_25d": torch.zeros(25, dtype=torch.float32),
            "tactile_next": torch.zeros((28, 7), dtype=torch.float32),
            "self_collision_next": torch.zeros(3, dtype=torch.float32),
            "is_mujoco": torch.tensor(0, dtype=torch.bool),
        }


class OXEVideoStreamingDataset(torch.utils.data.IterableDataset):
    """
    Colab-ready Open X-Embodiment video triplet streamer using `tensorflow_datasets`
    (GCS public OXE buckets: `bridge`, `fractal20220817_data`, `taco_play`).
    """

    GCS_BUCKET = "gs://gresearch/robotics"

    def __init__(
        self,
        dataset_names: Sequence[str] = ("fractal20220817_data", "taco_play"),
        img_size: int = 224,
        lam_stride: int = 4,
        max_episodes_per_dataset: int = 500,
    ):
        super().__init__()
        self.dataset_names = list(dataset_names)
        self.img_size = int(img_size)
        self.lam_stride = max(1, int(lam_stride))
        self.max_episodes_per_dataset = int(max_episodes_per_dataset)

    def __iter__(self):
        import tensorflow_datasets as tfds

        for name in self.dataset_names:
            builder = tfds.builder_from_directory(f"{self.GCS_BUCKET}/{name}/0.1.0")
            ds = builder.as_dataset(split="train", shuffle_files=True)
            ep_count = 0
            for ep in ds:
                steps = list(ep["steps"])
                if len(steps) < self.lam_stride + 2:
                    continue
                frames = []
                lang = "manipulate tabletop object"
                for st in steps:
                    obs = st["observation"]
                    img_key = "image" if "image" in obs else next(k for k in obs if "image" in k or "rgb" in k)
                    frames.append(obs[img_key].numpy())
                    if "natural_language_instruction" in obs:
                        raw_txt = obs["natural_language_instruction"].numpy()
                        lang = raw_txt.decode("utf-8") if isinstance(raw_txt, bytes) else str(raw_txt)
                for t in range(1, len(frames) - self.lam_stride, self.lam_stride):
                    yield {
                        "rgb_prev": _resize_chw_float(frames[t - 1], self.img_size),
                        "rgb_curr": _resize_chw_float(frames[t], self.img_size),
                        "rgb_next": _resize_chw_float(frames[t + self.lam_stride], self.img_size),
                        "task_text": lang,
                        "qpos_25d": torch.zeros(25, dtype=torch.float32),
                        "qpos_next_25d": torch.zeros(25, dtype=torch.float32),
                        "tactile_next": torch.zeros((28, 7), dtype=torch.float32),
                        "self_collision_next": torch.zeros(3, dtype=torch.float32),
                        "is_mujoco": torch.tensor(0, dtype=torch.bool),
                    }
                ep_count += 1
                if ep_count >= self.max_episodes_per_dataset:
                    break


class CachedOXEVideoDataset(Dataset):
    """
    Colab A100-optimized Open X-Embodiment triplet cache.

    Streams real-world robot manipulation clips from public GCS OXE buckets
    (`fractal20220817_data`, `taco_play`, `bridge`) once into compact uint8 RAM
    triplets so Stage 2 FSQ-LAM co-training runs at full A100 GPU speed with
    zero network bottlenecks and full random shuffling.
    """

    def __init__(
        self,
        dataset_names: Sequence[str] = ("fractal20220817_data", "taco_play"),
        img_size: int = 224,
        lam_stride: int = 4,
        max_clips: int = 2500,
        max_episodes_per_dataset: int = 250,
    ):
        self.img_size = int(img_size)
        self.clips: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        streamer = OXEVideoStreamingDataset(
            dataset_names=dataset_names,
            img_size=self.img_size,
            lam_stride=lam_stride,
            max_episodes_per_dataset=max_episodes_per_dataset,
        )
        for sample in streamer:
            p = (sample["rgb_prev"].numpy() * 255.0).clip(0, 255).astype(np.uint8)
            c = (sample["rgb_curr"].numpy() * 255.0).clip(0, 255).astype(np.uint8)
            n = (sample["rgb_next"].numpy() * 255.0).clip(0, 255).astype(np.uint8)
            self.clips.append((p, c, n, str(sample["task_text"])))
            if len(self.clips) >= int(max_clips):
                break
        print(f"[CachedOXEVideoDataset] Cached {len(self.clips)} real OXE triplets from {list(dataset_names)}")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        p, c, n, lang = self.clips[idx]
        return {
            "rgb_prev": torch.from_numpy(p).float().div_(255.0),
            "rgb_curr": torch.from_numpy(c).float().div_(255.0),
            "rgb_next": torch.from_numpy(n).float().div_(255.0),
            "task_text": lang,
            "qpos_25d": torch.zeros(25, dtype=torch.float32),
            "qpos_next_25d": torch.zeros(25, dtype=torch.float32),
            "tactile_next": torch.zeros((28, 7), dtype=torch.float32),
            "self_collision_next": torch.zeros(3, dtype=torch.float32),
            "is_mujoco": torch.tensor(0, dtype=torch.bool),
        }


class MixedCoTrainingDataset(Dataset):
    """
    Mixes External Video Clips (default 80%) with MuJoCo 25D/28D+Tactile Episodes (default 20%)
    during Stage 2 FSQ-LAM pretraining to align human/OXE and Shadow Hand latent action codes.
    Unifies spatial resolution and proprio dims across mixed sources so batch collation never fails.
    """

    def __init__(
        self,
        video_ds: Dataset,
        mujoco_ds: Optional[Dataset] = None,
        mujoco_ratio: float = 0.20,
        epoch_length: int = 1000,
        target_img_hw: Optional[Tuple[int, int]] = None,
        action_dim: Optional[int] = None,
    ):
        self.video_ds = video_ds
        self.mujoco_ds = mujoco_ds if (mujoco_ds is not None and len(mujoco_ds) > 0) else None
        self.mujoco_ratio = float(np.clip(mujoco_ratio, 0.0, 1.0))
        self.epoch_length = int(epoch_length)
        if target_img_hw is not None:
            self.target_img_hw = (int(target_img_hw[0]), int(target_img_hw[1]))
        elif self.mujoco_ds is not None and hasattr(self.mujoco_ds, "head_global_size"):
            self.target_img_hw = tuple(self.mujoco_ds.head_global_size)
        else:
            sz = int(getattr(video_ds, "img_size", 224))
            self.target_img_hw = (sz, sz)
        if action_dim is not None:
            self.action_dim = int(action_dim)
        elif self.mujoco_ds is not None and hasattr(self.mujoco_ds, "action_dim"):
            self.action_dim = int(self.mujoco_ds.action_dim)
        else:
            self.action_dim = 28

    def __len__(self) -> int:
        return self.epoch_length

    def _fit_rgb(self, t: torch.Tensor) -> torch.Tensor:
        th, tw = self.target_img_hw
        if t.shape[-2] != th or t.shape[-1] != tw:
            t = F.interpolate(t.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False).squeeze(0)
        return t

    def _fit_q(self, q: torch.Tensor) -> torch.Tensor:
        if q.shape[-1] == self.action_dim:
            return q
        if q.shape[-1] > self.action_dim:
            return q[..., : self.action_dim]
        pad = torch.zeros(self.action_dim - q.shape[-1], dtype=q.dtype)
        return torch.cat([q, pad], dim=-1)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        use_mj = (self.mujoco_ds is not None) and (np.random.random() < self.mujoco_ratio)
        if use_mj:
            sample = self.mujoco_ds[int(np.random.randint(0, len(self.mujoco_ds)))]
        else:
            sample = self.video_ds[int(np.random.randint(0, len(self.video_ds)))]
        return {
            "rgb_prev": self._fit_rgb(sample["rgb_prev"]),
            "rgb_curr": self._fit_rgb(sample["rgb_curr"]),
            "rgb_next": self._fit_rgb(sample["rgb_next"]),
            "task_text": sample["task_text"],
            "qpos_25d": self._fit_q(sample["qpos_25d"]),
            "qpos_next_25d": self._fit_q(sample["qpos_next_25d"]),
            "head_delta_3d": sample.get("head_delta_3d", torch.zeros(3, dtype=torch.float32)),
            "has_head_delta": sample.get("has_head_delta", torch.tensor(0, dtype=torch.bool)),
            "tactile_next": sample["tactile_next"],
            "self_collision_next": sample["self_collision_next"],
            "is_mujoco": sample["is_mujoco"],
        }
