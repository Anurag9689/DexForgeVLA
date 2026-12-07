<h1 align="center">DexForgeVLA</h1>
<p align="center">
  <b>28-DoF Physics-Grounded Dexterous Manipulation Studio, Opposing Vector-Field Grabability, Evolved Tactile Reflexes, Active Head Gaze, Multi-Physics USDCraft Workbench, Human N-Keyframe Imitation & Pluggable VLA Policy API Kit</b>
</p>

<p align="center">
  <a href="#quick-start-build--run">Quick Start</a> •
  <a href="#connect-your-own-vla-policy-api-kit">VLA Policy API Kit</a> •
  <a href="#key-features">Features</a> •
  <a href="#verified-benchmarks">Benchmarks</a> •
  <a href="#repository-structure">Architecture</a> •
  <a href="#roadmap">Roadmap</a>
</p>

![DexForgeVLA — 25-DoF Direct Joint Control, N-Keyframe Sequencer & Human Grasp Imitation](assets/docs/desktop_snap_keyframes_joints_1280x720.png)

---

## Philosophy & Mission: Simulation Freedom → Real-World Constraints

> **Our goal is simple:** harness **simulation's total freedom and controllability** to train robots that succeed under the **real world's constrained, noisy, and limited control** over their surroundings.

In simulation, we have superpowers the physical world denies us: omniscient 3D geometry & signed-distance fields, 28-zone tactile feedback, free-orbit human teaching via N-keyframes, arbitrary mass/friction/pose overrides, and instant resets across rigid, cloth, cable, soft, and articulated objects. In the real world, a robot gets limited camera viewpoints, partial observability, imperfect friction, and zero undo buttons.

**DexForgeVLA** bridges that gap by serving as:
1. **An easy, pluggable simulation environment (`vla_api/`)** where anyone can connect external VLA models in minutes (Python SDK or zero-dependency HTTP/JSON), and
2. **A grounded imitation-learning forge** (human N-keyframes + cross-object affordance transfer + DemoGen + active gaze + tactile distillation).

> **Honest Note on `v1.0.0`:** This is our **very first public release**. It is **not yet finished or "good enough" production software** — plenty of hard engineering remains (deformable cloth & articulated grasping reliability, scaling 28-DoF visuomotor imitation across all 46 assets, GPU/WebAssembly packaging, sim-to-real hardware bridges, and UX polish). We are shipping `v1.0.0` openly today while **constantly executing to improve it** so researchers, roboticists, and open-source contributors can build this vision together.

---

## Overview

**DexForgeVLA** is a full-stack dexterous robotics research and simulation platform built on **MuJoCo** for a **28-DoF manipulation rig**:
- **7-DoF Franka Emika Panda** robotic arm
- **18-DoF Shadow Dexterous Hand** with viscoelastic silicone fingertip contacts & **28 volumetric `<touch>` zones** + **6-DoF wrist force/torque**
- **3-DoF Active `1280×720` Head Camera Gimbal** (`Z → Y → X` pan/tilt/roll) + **`640×480` Wrist Camera**

Engineered to run comfortably on a single consumer laptop (**4 GiB VRAM GPU or CPU fallback**) with **zero Isaac Sim dependency**, **DexForgeVLA** combines geometry-aware grasp synthesis, evolved closed-loop tactile reflexes, deformable/articulated multi-physics objects, human-like N-keyframe imitation, and a **zero-dependency VLA Policy API Kit (`vla_api`)** so you can plug in **any external Vision-Language-Action (VLA) model** (OpenVLA, Octo, π0, SmolVLA, GR00T, TinyTactVLA, or custom PyTorch/JAX/ONNX policies) in minutes.

```mermaid
flowchart TD
    Scene["1.40m x 1.60m Workbench + 46 USDCraft v2 Multi-Physics Assets"]
    Human["Human Teaching (6 Eigengrasps + 25-DoF FK/IK + N-Keyframes + Webcam Freeze)"]
    Grab["Planning (Opposing Vector-Field Grabability + Cross-Object Imitation + HiGHS Q1)"]
    Micro["Verification (MuJoCo-Warp GPU / CPU Flexcomp Micro-Sim + 2-Sided Opposition Audit)"]
    Reflex["Closed-Loop Reflex (EGGROLL minGRU+Transformer 8 Hz Wiggle + TactileSafetyShield)"]
    Cam["Active Perception (3-DOF 1280x720 Head Gimbal + Wrist RGB + 28-Zone Touch + 6D F/T)"]
    API["Pluggable VLA Policy API Kit (vla_api Python SDK + HTTP/JSON Server)"]
    UI["Studio Interface (PySide6 Resizable Desktop Studio + Gradio Web Mode + JSONL Diagnostics)"]

    Scene --> Grab
    Human --> Grab
    Grab --> Micro
    Micro --> Reflex
    Reflex --> Cam
    Cam --> API
    API --> Reflex
    Scene --> UI
    Reflex --> UI
    Cam --> UI
```

---

## Key Features

### 1. Native PySide6 Desktop Studio (Resizable & Hideable Panes)
- **Interactive 3D Viewport** with free-orbit camera presets, non-blocking lock-free rendering, execution replay scrubber, and live playback speed control.
- **Hideable / Collapsible Workspace Panes** for distraction-free viewing (viewport + bottom camera strip).
- **Structured JSONL Diagnostics Tab** automatically tagging root causes (`NO_TWO_SIDED_CONTACT`, `ONE_FINGER_CHEAT_DETECTED`, `HIGH_JOINT_TRACKING_ERROR`, `PRE_GRASP_KNOCK_DISPLACEMENT`, `SHIELD_BACKOFF_TRIGGERED`).

### 2. Opposing Vector-Field Grabability & Wrench-Space Planning
- Formulates grasping as **3D vector-field cancellation**: outward object fields canceled head-on by opposing palm/finger-pad fields plus closed cross-sectional **`e_spiral_loop`** wrapping (`grabability/`).
- Paired with **HiGHS 6-DoF Ferrari-Canny $Q_1$** force-closure scoring and **Lynch & Mason** anti-tip planar pushing (`tactile/wrench_space.py`, `tactile/physics_grasp_synthesizer.py`).

### 3. Evolved Neural Tactile Reflex (NVIDIA EGGROLL `m4_l4_v5`) + Physics Realism Audit
- Lightweight **`minGRU + Causal Transformer`** reflex (`879 KB` production checkpoint bundled at `checkpoints/eggroll_tactile_engine.pt`) performing **8 Hz tactile micro-wiggle ("feel-for-the-valley")** contact stabilization (`evolution/`).
- Enforces a strict **2-Sided Opposition Audit** ($\ge 110^\circ$ contact normal opposition) to reject unrealistic single-finger stiction ("fake lifts"), plus a built-in **Side-by-Side A/B Benchmark Comparator**.

### 4. Pure-Python `USDCraft v2 → MuJoCo + <flexcomp>` Workbench (Zero Isaac Sim)
- Expanded **`1.40m × 1.60m`** ESD laboratory workbench with **46 curated real-world assets (`21 MB`)** spanning **5 physics classes**: `17 rigid`, `11 flex_cloth`, `7 flex_rod`, `6 flex_soft`, and `5 articulated` hinged tools (`assets/usdcraft_mujoco/`).

### 5. Human Grasp Snapshot Studio, 25-DoF Control & Cross-Object N-Keyframe Imitation
- **6 Human Eigengrasp Synergies**, **MediaPipe Webcam Hand Freeze**, **SDF Micro-Snap**, and **25-DoF Bidirectional FK ↔ IK Joint Sliders** (`7` arm + `18` Shadow Hand).
- **N-Keyframe Sequencer with Middle `★ Ideal Grasp` Anchor** + **Improvisational Cross-Object Affordance Transfer** (`tactile/keyframe_imitation_learner.py`) — e.g., teaching a human handle wrap on a horizontal `dumbbell` transfers zero-shot to the vertical shaft of an unseen `t_tool` while avoiding the overhanging head.
- **DemoGen 28-DoF HDF5 Multiplier** (`scripts/demogen_from_snapshots.py`) to amplify human keyframes into randomized `TinyTactVLA v2` datasets.

### 6. Active 3-DOF `1280×720` Head Gimbal & `TinyTactVLA v2`
- Hand-centered `ActiveHeadCameraController` (`tactile/head_camera_controller.py`) and dual-scale foveated **`TinyTactVLA v2`** (`35.37M` params, `0.532 GB` peak VRAM, `224×392` global + `224×224` 50% fovea + `AuxGazeHead`).

| Expanded USDCraft Workbench (Articulated Lemon Squeezer) | Active 3-DOF `1280×720` Head Camera Gimbal |
| :---: | :---: |
| ![Expanded Workbench](assets/docs/desktop_usdcraft_expanded_workbench.png) | ![Active Head Camera](assets/docs/desktop_active_head_cam.png) |

| Opposing Vector-Field Grabability (`83.5%`, `209.7°` Wrap) | EGGROLL Tactile Reflex A/B Evaluator |
| :---: | :---: |
| ![Open3D Grabability](assets/docs/open3d_grabability_soda_side.png) | ![A/B Compare Tab](assets/docs/desktop_ab_compare_tab.png) |

| Laboratory & Viscoelastic Silicone Contact Overhaul (Before vs. After) |
| :---: |
| ![Realistic Scene Overhaul](assets/docs/realistic_scene_comparison.png) |

---

## Verified Benchmarks

### EGGROLL Neural Tactile Reflex Head-to-Head (`272` Trials: `136` Val + `136` Held-Out)

| Policy | Passed / 272 | Pass Rate | Mean Fitness | Audited Fake Lifts | NaN Trials |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pre-Step-5 `open_loop` | 213 / 272 | 78.3% | 7.64 | 7 | 0 |
| Post-Step-5 `open_loop` *(table compliance)* | 236 / 272 | 86.8% | 8.20 | 5 | 0 |
| **Production `m4_l4_v5_gen220` (`checkpoints/eggroll_tactile_engine.pt`)** | **243 / 272** | **89.3%** | **8.69** | **1** | **0** |

### 46-Asset `USDCraft v2` Multi-Physics Stress Test (`evaluation/benchmarks/usdcraft_stress_results.json`)

| Physics Class | Assets | Crashes | Strict 2s Pass | Top Sim-Verified | Mean Lift (cm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rigid` | 17 | 0 | 14 / 17 (82.4%) | 17 / 17 (100.0%) | 12.85 |
| `flex_soft` | 6 | 0 | 5 / 6 (83.3%) | 6 / 6 (100.0%) | 12.43 |
| `flex_rod` | 7 | 0 | 4 / 7 (57.1%) | 4 / 7 (57.1%) | 6.30 |
| `flex_cloth` | 11 | 0 | 5 / 11 (45.5%) | 4 / 11 (36.4%) | 2.31 |
| `articulated` | 5 | 0 | 2 / 5 (40.0%) | 5 / 5 (100.0%) | 11.63 |
| **Total** | **46** | **0** | **30 / 46 (65.2%)** | **36 / 46 (78.3%)** | **9.14** |

### Vision-Tactile Policy (`TinyTactVLA`)
- **RGB-only contact detection:** **`93.8%` accuracy (`F1 = 0.952`)** via auxiliary tactile distillation.
- **Inference speed & memory:** **`58.0 ms`** per chunk on RTX 3050 (`21×` faster than 554.7M Diffusion Policy), **`0.532 GB`** peak VRAM (v2 28-DoF), **`0`** self-collisions.

---

## Quick Start: Build & Run

### Prerequisites
- **OS:** Linux (Ubuntu 22.04+ / Fedora), Windows 10/11, or macOS (Apple Silicon / Intel)
- **Python:** `3.10` or `3.11` (recommended via Conda / Miniconda)
- **Hardware:** NVIDIA GPU (4+ GiB VRAM) recommended for CUDA Warp micro-sim & training; **CPU fallback works out of the box** for simulation and studio usage.

### 1. Clone & Create Environment

```bash
git clone https://github.com/Anurag9689/DexForgeVLA.git
cd DexForgeVLA

conda create -n dex python=3.11 -y
conda activate dex

# Install PyTorch for your CUDA/CPU platform first (example for CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install DexForgeVLA dependencies:
pip install -r requirements_studio.txt

# Optional (NVIDIA GPU): GPU-accelerated MuJoCo-Warp micro-sim verification
pip install warp-lang mujoco-warp
```

### 2. Fetch Robot Meshes (`mujoco_menagerie` Sparse Checkout)

`franka_shadow_scene.xml` uses the official DeepMind Franka Panda, Shadow Hand, and RealSense D435i meshes. Fetch **only those 3 models** (skipping the rest of the 557 MB repo):

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie
git sparse-checkout set franka_emika_panda shadow_hand realsense_d435i
cd ..
```

*(Optional — only needed for MediaPipe Webcam Hand Teleop / Freeze):*

```bash
mkdir -p models
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### 3. Run DexForgeVLA

```bash
# Launch the Native PySide6 Desktop Studio (recommended)
python physics_grasp_gui.py

# Or launch directly via the desktop entrypoint
python physics_grasp_desktop.py

# Launch legacy Gradio Web UI (pass --share for a public temporary link)
python physics_grasp_gui.py --web --port 7861

# Run headless backend + GUI self-test (great sanity check after install)
python physics_grasp_gui.py --self-test

# Run the 46-asset USDCraft multi-physics stress benchmark
python scripts/stress_test_usdcraft.py

# Run unit & integration test suites
python -m unittest tests/test_vla_api.py tests/test_human_grasp_snapshot_studio.py
```

> **Rendering Backend Tips:**
> - **Linux with NVIDIA GPU:** `export MUJOCO_GL=egl` (default in our scripts).
> - **Headless Linux CPU server / Docker (no GPU):** `export MUJOCO_GL=osmesa`.
> - **Windows / macOS:** Leave `MUJOCO_GL` unset (uses native OpenGL / GLFW).

---

## Connect Your Own VLA (Policy API Kit)

The **`vla_api/`** package provides a clean, zero-extra-dependency SDK and HTTP/JSON bridge so **any external VLA** (OpenVLA, Octo, π0, SmolVLA, GR00T, TinyTactVLA, or your own PyTorch/JAX/ONNX model) can control **DexForgeVLA's** 28-DoF robot and 46-asset workbench — **even if your VLA runs in a completely different conda environment or on a remote GPU server without MuJoCo installed.**

### Standardized Observation & Action Contract

| Field | Shape / Type | Description |
| :--- | :--- | :--- |
| `obs.head_rgb` | `(720, 1280, 3)` `uint8` | Active 3-DOF head gimbal RGB stream |
| `obs.wrist_rgb` | `(480, 640, 3)` `uint8` | In-hand wrist camera RGB stream |
| `obs.head_depth` / `wrist_depth` | `(H, W)` `float32` *(optional)* | Metric depth maps in meters |
| `obs.qpos_28d` / `qvel_28d` | `(28,)` `float32` | `[0:7]` Franka arm, `[7:25]` Shadow Hand, `[25:28]` Head gimbal `[pan_z, tilt_y, roll_x]` |
| `obs.tactile_fingertips_5d` | `(5,)` `float32` | Normal contact forces (N): `[thumb, index, middle, ring, little]` |
| `obs.tactile_zones_28x7` | `(28, 7)` `float32` | Whole-hand + arm skin `[rel_x, rel_y, rel_z, f_n, f_sx, f_sy, slip]` |
| `obs.wrist_ft_6d` | `(6,)` `float32` | Gravity-free external wrist wrench `[fx, fy, fz, tx, ty, tz]` |
| `obs.arm_torques_7d` | `(7,)` `float32` | Franka joint torques (N·m) |
| `obs.instruction` | `str` | Natural language task prompt |

**Supported `ActionChunk.mode` Values** (single step `(D,)` or action chunk `(K, D)`):
- **`absolute_28d` / `delta_28d`**: Full 7 arm + 18 Shadow Hand + 3 active head gimbal targets (rad).
- **`absolute_25d` / `delta_25d`**: 7 arm + 18 Shadow Hand targets — **active 3-DOF head gimbal auto-tracks the hand automatically!**
- **`absolute_13d` / `delta_13d`**: 7 arm + 6 hand synergies (compatible with upstream DexGraspVLA checkpoints) — **auto-mapped to 18-DoF Shadow Hand + auto head tracking!**

---

### Option A: Connect In-Process (Python SDK — ~15 Lines)

Subclass `BaseVLAPolicy` and pass it directly to `DexGraspEnvBridge` + `run_vla_rollout`:

```python
import numpy as np
from physics_grasp_gui import PhysicsGraspStudio
from vla_api import ActionChunk, BaseVLAPolicy, DexGraspEnvBridge, ObservationPacket, run_vla_rollout

class MyCustomVLA(BaseVLAPolicy):
    name = "my_custom_vla"
    action_mode = "delta_25d"  # Active 3-DOF head gimbal tracks the hand automatically

    def reset(self, instruction: str, metadata=None) -> None:
        super().reset(instruction, metadata)
        # Reset recurrent / KV-cache state here

    def predict(self, obs: ObservationPacket) -> ActionChunk:
        # Run your PyTorch / JAX / ONNX model on obs.head_rgb, obs.wrist_rgb,
        # obs.qpos_28d, obs.tactile_zones_28x7, obs.instruction ...
        action_chunk = np.zeros((4, 25), dtype=np.float32)  # K=4 receding-horizon chunk
        return ActionChunk(actions=action_chunk, mode="delta_25d", control_hz=20.0)

studio = PhysicsGraspStudio(show_viewer=False)
studio.spawn_scene(shape_choice="soda_can", seed=42, num_clutter=1)

bridge = DexGraspEnvBridge(studio=studio, use_safety_shield=True, auto_track_head=True)
result = run_vla_rollout(
    policy=MyCustomVLA(),
    bridge=bridge,
    instruction="pick up the soda can",
    max_steps=80,
    exec_horizon=4,
    save_video_path="rollout.mp4",
)
print(result.summary_dict())
studio.close()
```

---

### Option B: Connect Out-of-Process Over HTTP/JSON (Separate Conda Env / Remote GPU)

Host your VLA model (e.g., OpenVLA, Octo, π0, SmolVLA, or a remote A100 server) using the zero-dependency `VLAPolicyServer` — **only `vla_api` + `numpy` (and optional `Pillow`) are required on the model machine, zero MuJoCo install needed!**

**Terminal 1 — Inside your VLA model's Python environment (or remote GPU server):**

```bash
python -m vla_api.server --policy vla_api.example_custom_vla:ExampleReachAndCloseVLA --host 0.0.0.0 --port 8000
```

**Terminal 2 — Inside DexForgeVLA (`dex` environment):**

```bash
# Evaluate your remote VLA on any procedural or USDCraft object from the CLI
python -m vla_api.cli \
  --policy http://127.0.0.1:8000 \
  --object soda_can \
  --instruction "pick up the soda can" \
  --steps 80 \
  --save-video my_vla_rollout.mp4

# Built-in TinyTactVLA checkpoint evaluation:
python -m vla_api.cli --policy tinytact --checkpoint path/to/tinytact_v2.pt --object bottle --steps 80
```

#### HTTP Wire Protocol (`VLAPolicyServer`)
- `GET /health` → `{"status": "ok", "schema_version": "1.0.0", "policy": {...}}`
- `POST /reset` → body `{"instruction": "...", "metadata": {...}}`
- `POST /predict` → body `ObservationPacket.to_json_dict()` → returns `ActionChunk.to_json_dict()` + `server_latency_ms`

See [vla_api/example_custom_vla.py](vla_api/example_custom_vla.py) for a complete runnable template.

---

## Training & Data Generation

- **Generate 28-DoF VLA Datasets from Human Keyframes (DemoGen):**
  ```bash
  python scripts/demogen_from_snapshots.py --help
  ```
- **Train `TinyTactVLA v2` (28-DoF Foveated Active Gaze):**
  See [train_tinytact_v2_colab.ipynb](train_tinytact_v2_colab.ipynb) and `tinytact_vla/train_policy.py`.
- **Train Upstream Diffusion Policy Controller:**
  ```bash
  python train.py --config-name train_procedural_rtx3050
  ```
- **Run NVIDIA EGGROLL Tactile Evolution:**
  See `scripts/l4_run_eggroll.sh` and `evolution/`.

---

## Repository Structure

```text
DexForgeVLA/
├── physics_grasp_desktop.py      # Native PySide6 Desktop Studio GUI (resizable/hideable panes)
├── physics_grasp_gui.py          # Core PhysicsGraspStudio backend + legacy Gradio web UI
├── mujoco_interface.py           # Thread-safe 28-DoF MuJoCo runtime & dual-res offscreen renderer
├── franka_shadow_scene.xml       # 28-DoF Franka Panda + Shadow Hand + Active Head Gimbal scene
├── vla_api/                      # Pluggable VLA Policy API Kit (Python SDK + HTTP server + CLI)
├── tactile/                      # Grasp synthesizer, SDF/IK/Warp verifier, 28-zone tactile,
│                                 #   human snapshots, N-keyframe cross-object imitation, active head cam
├── grabability/                  # Opposing vector-field grabability & spiral-loop wrap engine
├── evolution/                    # NVIDIA EGGROLL neural tactile reflex (minGRU + Causal Transformer)
├── tinytact_vla/                 # Compact 35M dual-scale foveated 28-DoF Vision-Tactile-Action policy
├── teleop/                       # MediaPipe 21-keypoint webcam hand teleoperation & SO(3) filters
├── assets/
│   ├── usdcraft_importer/        # Pure-Python USDCraft v2 -> MuJoCo + <flexcomp> converter
│   ├── usdcraft_mujoco/          # 46 curated multi-physics assets (rigid, cloth, rod, soft, articulated)
│   ├── human_grasp_snapshots/    # 6 human eigengrasp archetypes + authored N-keyframe demos
│   └── docs/                     # Showcase screenshots
├── checkpoints/
│   └── eggroll_tactile_engine.pt # Production m4_l4_v5 neural tactile reflex (879 KB)
├── diagnostics/                  # Structured JSONL telemetry & automated failure cause tagger
├── evaluation/                   # GPU stress harness, evaluation scripts & benchmark JSONs
├── controller/ & planner/        # Upstream DexGraspVLA diffusion controller & VLM planner
├── scripts/                      # Stress testing, DemoGen & Colab/A100 automation scripts
└── tests/                        # 70+ unit, physics realism, studio, and VLA API test modules
```

---

## Standalone Desktop Executables (Windows, Linux & macOS)

Want to run **DexForgeVLA** with zero Python or Conda setup? Standalone bundles include MuJoCo, PySide6, the Franka + Shadow Hand + D435i robot meshes, all 46 USDCraft multi-physics assets, the production EGGROLL tactile reflex checkpoint, and the built-in VLA Policy API Kit:

- **Pre-built Downloads:** Grab the latest archive from **[GitHub Releases](https://github.com/Anurag9689/DexForgeVLA/releases)**:
  - **Windows (x64):** `DexForgeVLA-windows-x64.zip` → extract and double-click `DexForgeVLA.exe`
  - **Linux (x64):** `DexForgeVLA-linux-x64.tar.gz` → extract and run `./DexForgeVLA/DexForgeVLA`
  - **macOS (Apple Silicon):** `DexForgeVLA-macos-arm64.zip` → extract and open `DexForgeVLA.app`
- **Build Locally on Any OS:**
  ```bash
  pip install pyinstaller
  python packaging/build_desktop.py
  ```
- **Automated Cross-Platform Release CI:** Pushing any version tag (e.g. `git tag v1.0.0 && git push origin v1.0.0`) or manually triggering **Actions → Build Desktop Binaries** compiles, self-tests (`--self-test`), and publishes all three OS binaries automatically via [.github/workflows/build-desktop-binaries.yml](.github/workflows/build-desktop-binaries.yml).

---

## Roadmap

- [x] **Standalone Cross-Platform Desktop Binaries** — Bundled executables & automated GitHub Actions release pipeline for **Windows, Linux, and macOS** (`desktop_launcher.py`, `packaging/dexforgevla.spec`).
- [ ] **Native Web Studio (`mujoco_wasm` + React/Dockview)** — Browser-native 60 FPS WebGL studio with serverless WASM + ONNX EGGROLL sandbox mode and optional FastAPI WebSocket full-engine backend.
- [ ] **Large-Scale `TinyTactVLA v2` 28-DoF Training** — Scaling active-gaze visuotactile policies across all 46 USDCraft rigid, soft, cloth, rod, and articulated assets.
- [ ] **Monocular Video → Automatic `★ Ideal Grasp` Keyframe Extraction** — Auto-extracting human N-keyframes directly from smartphone videos.

---

## What We Need to Improve & Contributing

`v1.0.0` is an early foundation — here is where we are actively executing and where **contributors are warmly welcome**:
- **Deformable & Articulated Reliability:** Pushing `flex_cloth` (`45.5%`) and `articulated` hinged tools (`40.0%`) toward `85%+` via tactile table-sliding pinches and handle-locking policies.
- **Large-Scale Imitation Learning:** Expanding `TinyTactVLA v2` (28-DoF) + DemoGen datasets across all 46 USDCraft assets and adding richer domain randomization for sim-to-real transfer.
- **Pluggable VLA Ecosystem:** Adding ready-made adapter examples for OpenVLA, Octo, π0, SmolVLA, and GR00T via `vla_api/`.
- **Browser & Desktop Polish:** Shipping a native WebAssembly (`mujoco_wasm` + ONNX EGGROLL) web sandbox, GPU-enabled desktop installers, and smoother UI ergonomics.
- **Real-Robot Bridges:** Validating policies trained under DexForgeVLA's simulation freedom on real constrained hardware arms & tactile hands.

Issues, PRs, new object packs, VLA adapters, and failure reports are all encouraged — open an issue or PR at [github.com/Anurag9689/DexForgeVLA](https://github.com/Anurag9689/DexForgeVLA).

---

## Acknowledgements & Citation

**DexForgeVLA** extends and builds upon [Psi-Robot/DexGraspVLA](https://github.com/Psi-Robot/DexGraspVLA) alongside [MuJoCo](https://mujoco.org/), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [USDCraft](https://usdcraft.github.io/), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), and [MediaPipe](https://developers.google.com/mediapipe).

```bibtex
@misc{zhong2025dexgraspvla,
      title={DexGraspVLA: A Vision-Language-Action Framework Towards General Dexterous Grasping},
      author={Yifan Zhong and Xuchuan Huang and Ruochong Li and Ceyao Zhang and Zhang Chen and Tianrui Guan and Fanlian Zeng and Ka Num Lui and Yuyao Ye and Yitao Liang and Yaodong Yang and Yuanpei Chen},
      year={2025},
      eprint={2502.20900},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2502.20900},
}
```
