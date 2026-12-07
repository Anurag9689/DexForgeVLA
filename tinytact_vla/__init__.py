"""
TinyTactVLA v2: Compact (~31M Trainable Params) Video-Pretrained Latent-Action VLA
with Active 3-DOF Head Gaze Control, Dual-Scale 16:9 HD + Fovea Vision, and
Privileged Tactile Distillation for 28-DoF Dexterous Manipulation.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class TinyTactVLAConfig:
    """Architecture and training hyperparameters for TinyTactVLA (v2 28-DoF default, 25-DoF compatible)."""

    # Vision & Language Front-End
    vision_model_name: str = "vit_small_patch14_dinov2.lvd142m"
    vision_pretrained: bool = True
    img_size: int = 224
    head_global_size: Tuple[int, int] = (224, 392)  # (H, W) 16:9 exact multiples of patch14 -> 16x28=448 tokens
    fovea_crop_ratio: float = 0.5
    use_head_fovea: bool = True
    use_head_pose_encoder: bool = True
    use_aux_gaze: bool = True
    vision_dim: int = 384
    d_model: int = 384
    num_perceiver_tokens: int = 24
    num_keypoints: int = 16       # spatial-softmax keypoint tokens per camera (explicit "where")
    perceiver_layers: int = 2
    perceiver_heads: int = 6

    language_backend: str = "auto"  # "auto", "minilm", "local_hash", "precomputed"
    num_lang_tokens: int = 4

    # Unsupervised FSQ Latent Action Model (Approach B) & V-JEPA World Model
    fsq_levels: Tuple[int, ...] = (8, 5, 5, 5)  # 1,000 implicit codes, zero collapse
    lam_layers: int = 4
    lam_heads: int = 6
    motion_loss_alpha: float = 3.0
    ema_decay: float = 0.996

    # Student Policy Transformer & Rectified Flow-Matching Head (28-DoF default, 25-DoF legacy)
    policy_layers: int = 6
    policy_heads: int = 6
    flow_layers: int = 4
    flow_heads: int = 6
    action_dim: int = 28          # 7 arm + 18 Shadow Hand + 3 head gimbal actuators
    proprio_dim: Optional[int] = None
    action_horizon: int = 16      # 16-step action chunks (~0.8s at 20 Hz)
    flow_infer_steps: int = 6     # 6 Euler ODE steps (~20 ms on RTX 3050)
    proprio_dropout_p: float = 0.25
    wrist_dropout_p: float = 0.05
    head_pose_dropout_p: float = 0.05

    # Privileged Auxiliary Tactile + Gaze Distillation Targets (Training-Only!)
    num_tactile_zones: int = 28
    tactile_zone_feat_dim: int = 7
    wrist_wrench_dim: int = 6
    arm_torque_dim: int = 7
    self_col_dim: int = 3

    # Loss weights (balanced so normalized action flow never gets starved by CE / tactile scales)
    w_flow: float = 10.0
    w_smooth: float = 0.05
    w_latent_prior: float = 0.05
    w_aux_tactile: float = 0.10
    w_aux_self_col: float = 0.15
    head_action_loss_weight: float = 0.60
    aux_gaze_loss_weight: float = 0.25

    dropout: float = 0.1

    def __post_init__(self) -> None:
        self.action_dim = int(self.action_dim)
        if self.proprio_dim is None:
            self.proprio_dim = self.action_dim
        self.head_global_size = (int(self.head_global_size[0]), int(self.head_global_size[1]))


from tinytact_vla.encoders import (
    FrozenDINOv2Small,
    HeadPoseEncoder,
    PerceiverResampler,
    PluggableLanguageEncoder,
    SpatialSoftmaxKeypoints,
)
from tinytact_vla.latent_action_world_model import (
    FiniteScalarQuantizer,
    MotionWeightedFSQ_LAM,
)
from tinytact_vla.policy import (
    AuxGazeHead,
    AuxTactileDistillationHead,
    FlowMatchingActionHead,
    FlowMatchingActionHead25D,
    TinyTactVLA,
)
from tinytact_vla.datasets import (
    MuJoCoTactile25DDataset,
    MuJoCoTactile28DDataset,
)

__all__ = [
    "TinyTactVLAConfig",
    "FrozenDINOv2Small",
    "HeadPoseEncoder",
    "PerceiverResampler",
    "PluggableLanguageEncoder",
    "SpatialSoftmaxKeypoints",
    "FiniteScalarQuantizer",
    "MotionWeightedFSQ_LAM",
    "AuxGazeHead",
    "AuxTactileDistillationHead",
    "FlowMatchingActionHead",
    "FlowMatchingActionHead25D",
    "TinyTactVLA",
    "MuJoCoTactile25DDataset",
    "MuJoCoTactile28DDataset",
]
