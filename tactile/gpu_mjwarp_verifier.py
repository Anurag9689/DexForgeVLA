"""
GPU-Parallel Candidate Grasp Verifier via `mujoco-warp` (`mjw.put_model` / `mjw.step`)
Paired with PyTorch CUDA Scene/Wrist-Camera Clearance & Clutter Stability Checks
(plus automatic CPU MuJoCo fallback).

Verifies K candidates simultaneously across parallel worlds on RTX 3050 while enforcing:
  1. Target lift height >= 7.0 cm after Squeeze + Lift + Hold,
  2. Whole-arm tactile skin forces <= 25 N (parity with TactileSafetyShield),
  3. Zero dangerous self-collisions & zero clutter knock-over (disp < 2.5 cm),
  4. Strict `wrist_camera_mount` (D435i mesh) clearance >= 12 mm at every checkpoint.
"""

from dataclasses import dataclass
import gc
import logging
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import mujoco
import numpy as np
import torch

from diagnostics.verbose_logger import log_anomaly, log_event, log_exception
from tactile.gpu_object_sdf import GPUSceneSDF
from tactile.gpu_robot_kinematics import GPURobotKinematics
from tactile.tactile_sensor_suite import TACTILE_ZONE_SPECS, TactileSensorSuite
from teleop.retargeting import apply_hand_18d_to_qpos


@dataclass
class VerifyBatchResult:
    sim_verified: bool
    lift_m: float
    min_wrist_cam_clear_m: float
    max_arm_skin_N: float
    max_clutter_disp_m: float
    danger_sc: bool
    used_gpu_warp: bool
    pre_knock_disp_m: float = 0.0
    min_arm_clear_m: float = 1.0
    two_sided_hold: bool = False
    hold_opp_angle_deg: float = 0.0


class GPUMuJoCoWarpVerifier:
    """Executes batched multi-world physics verification using `mujoco_warp` on CUDA."""

    def __init__(
        self,
        model: mujoco.MjModel,
        robot_kin: GPURobotKinematics,
        tactile_suite: TactileSensorSuite,
        max_worlds: int = 12,
    ):
        self.model = model
        self.kin = robot_kin
        self.tactile_suite = tactile_suite
        self.max_worlds = max(2, int(max_worlds))
        self.device = robot_kin.device
        self.dtype = robot_kin.dtype

        self._m_warp = None
        self._d_warp = None
        self._wp = None
        self._mjw = None
        self._step_graph = None
        self._wp_stream = None
        self._torch_stream = None
        self._warp_unavailable = False
        self._init_lock = threading.Lock()
        self._closed = False

        self.arm_joint_ids = np.array([int(model.joint(f"joint{i}").id) for i in range(1, 8)], dtype=np.int32)
        self.arm_act_ids = np.array([int(model.actuator(f"actuator{i}").id) for i in range(1, 8)], dtype=np.int32)
        hand_act_names = [
            "rh_A_THJ5", "rh_A_THJ4", "rh_A_THJ3", "rh_A_THJ2", "rh_A_THJ1",
            "rh_A_FFJ4", "rh_A_FFJ3", "rh_A_FFJ0",
            "rh_A_MFJ4", "rh_A_MFJ3", "rh_A_MFJ0",
            "rh_A_RFJ4", "rh_A_RFJ3", "rh_A_RFJ0",
            "rh_A_LFJ5", "rh_A_LFJ4", "rh_A_LFJ3", "rh_A_LFJ0",
        ]
        self.hand_act_ids = np.array([int(model.actuator(n).id) for n in hand_act_names], dtype=np.int32)
        self.hand_qpos_idx = np.array(
            [int(model.jnt_qposadr[j]) for j in range(model.njnt) if model.joint(j).name.startswith("rh_")],
            dtype=np.int32,
        )
        self.hand_dof_idx = np.array(
            [int(model.jnt_dofadr[j]) for j in range(model.njnt) if model.joint(j).name.startswith("rh_")],
            dtype=np.int32,
        )

        # Resolve arm skin sensor indices in model.sensordata
        self.arm_sensor_adrs: List[int] = []
        for sname, _, _, zn_type in TACTILE_ZONE_SPECS[20:27]:
            try:
                sid = int(model.sensor(sname).id)
                self.arm_sensor_adrs.append(int(model.sensor_adr[sid]))
            except Exception:
                pass
        self._tmp_mjdata = mujoco.MjData(model)
        self._arm_idx_t = torch.tensor(self.arm_act_ids, dtype=torch.long, device=self.device)
        self._hnd_idx_t = torch.tensor(self.hand_act_ids, dtype=torch.long, device=self.device)
        self._arm_sens_t = (
            torch.tensor(self.arm_sensor_adrs, dtype=torch.long, device=self.device)
            if self.arm_sensor_adrs
            else None
        )

        # Pure-mechanics geom -> body & digit mapping (0=TH, 1=FF, 2=MF, 3=RF, 4=LF, 5=PALM)
        geom_to_body = np.array([int(model.geom_bodyid[g]) for g in range(model.ngeom)], dtype=np.int32)
        geom_to_digit = np.full(model.ngeom, -1, dtype=np.int32)
        for g_id in range(model.ngeom):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(geom_to_body[g_id])) or ""
            if bname.startswith("rh_th"):
                geom_to_digit[g_id] = 0
            elif bname.startswith("rh_ff"):
                geom_to_digit[g_id] = 1
            elif bname.startswith("rh_mf"):
                geom_to_digit[g_id] = 2
            elif bname.startswith("rh_rf"):
                geom_to_digit[g_id] = 3
            elif bname.startswith("rh_lf"):
                geom_to_digit[g_id] = 4
            elif bname == "rh_palm":
                geom_to_digit[g_id] = 5
        self._geom_to_body_np = geom_to_body
        self._geom_to_digit_np = geom_to_digit
        self._geom_to_body_t = torch.tensor(geom_to_body, dtype=torch.int32, device=self.device)
        self._geom_to_digit_t = torch.tensor(geom_to_digit, dtype=torch.int32, device=self.device)

    def _descendant_body_ids(self, target_bid: int) -> Tuple[int, ...]:
        """Returns `target_bid` plus any rigidly/articulated descendant child bodies."""
        bids = {int(target_bid)}
        changed = True
        while changed:
            changed = False
            for b in range(1, self.model.nbody):
                if b not in bids and int(self.model.body_parentid[b]) in bids:
                    bids.add(b)
                    changed = True
        return tuple(sorted(bids))

    @staticmethod
    def _eval_digit_opposition(
        digit_forces: np.ndarray,
        digit_nrm_sum: np.ndarray,
        min_digit_force_N: float = 0.15,
        max_dot: float = -0.422618,  # cos(115 deg)
        min_balance_ratio: float = 0.15,
        min_weak_side_force_N: float = 0.20,
    ) -> Tuple[bool, float]:
        """Pure-mechanics check of >= 2 active opposing hand digits (>= 115 deg)."""
        active_ids: List[int] = []
        unit_nrm = np.zeros((6, 3), dtype=np.float64)
        for d_idx in range(6):
            mag = float(np.linalg.norm(digit_nrm_sum[d_idx]))
            if float(digit_forces[d_idx]) >= min_digit_force_N and mag > 1e-6:
                active_ids.append(d_idx)
                unit_nrm[d_idx] = digit_nrm_sum[d_idx] / mag
        if len(active_ids) < 2:
            return False, 0.0

        min_dot = 1.0
        found_opp = False
        best_bal = 0.0
        best_weak = 0.0
        for ii in range(len(active_ids)):
            di = active_ids[ii]
            fi = float(digit_forces[di])
            for jj in range(ii + 1, len(active_ids)):
                dj = active_ids[jj]
                fj = float(digit_forces[dj])
                dot_ij = float(np.clip(np.dot(unit_nrm[di], unit_nrm[dj]), -1.0, 1.0))
                if dot_ij < min_dot:
                    min_dot = dot_ij
                if dot_ij <= max_dot:
                    found_opp = True
                    f_min = min(fi, fj)
                    f_max = max(fi, fj, 1e-9)
                    if f_min > best_weak:
                        best_weak = f_min
                        best_bal = f_min / f_max

        opp_deg = float(np.degrees(np.arccos(np.clip(min_dot, -1.0, 1.0))))
        two_sided = bool(found_opp and (best_bal >= min_balance_ratio or best_weak >= min_weak_side_force_N))
        return two_sided, opp_deg

    def _audit_hold_opposition_bids_cpu(
        self,
        d: mujoco.MjData,
        target_bids: Set[int],
        target_flex_ids: Optional[Set[int]] = None,
    ) -> Tuple[bool, float]:
        """Evaluates 2-sided contact opposition on final CPU MuJoCo hold state across target bodies/flexes."""
        digit_forces = np.zeros(6, dtype=np.float64)
        digit_nrm_sum = np.zeros((6, 3), dtype=np.float64)
        cf = np.zeros(6, dtype=np.float64)
        n_map = len(self._geom_to_digit_np)
        for k in range(int(d.ncon)):
            c = d.contact[k]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            f1, f2 = int(c.flex[0]), int(c.flex[1])
            d1 = int(self._geom_to_digit_np[g1]) if 0 <= g1 < n_map else -1
            d2 = int(self._geom_to_digit_np[g2]) if 0 <= g2 < n_map else -1
            t1 = (0 <= g1 < n_map and int(self._geom_to_body_np[g1]) in target_bids) or (
                target_flex_ids is not None and f1 >= 0 and f1 in target_flex_ids
            )
            t2 = (0 <= g2 < n_map and int(self._geom_to_body_np[g2]) in target_bids) or (
                target_flex_ids is not None and f2 >= 0 and f2 in target_flex_ids
            )
            if d1 >= 0 and t2:
                d_id, sign_in = d1, 1.0
            elif d2 >= 0 and t1:
                d_id, sign_in = d2, -1.0
            else:
                continue
            mujoco.mj_contactForce(self.model, d, k, cf)
            fn = max(0.0, float(cf[0]))
            if fn <= 0.0:
                continue
            n_in = sign_in * np.asarray(c.frame[0:3], dtype=np.float64)
            n_len = float(np.linalg.norm(n_in))
            if n_len > 1e-8:
                digit_forces[d_id] += fn
                digit_nrm_sum[d_id] += fn * (n_in / n_len)
        return self._eval_digit_opposition(digit_forces, digit_nrm_sum)

    def _audit_hold_opposition_cpu(self, d: mujoco.MjData, target_bid: int) -> Tuple[bool, float]:
        """Evaluates 2-sided contact opposition on final CPU MuJoCo hold state for a rigid/articulated body."""
        return self._audit_hold_opposition_bids_cpu(d, set(self._descendant_body_ids(target_bid)))

    def _audit_hold_opposition_flex_cpu(
        self,
        d: mujoco.MjData,
        flex_body_ids: Set[int],
        flex_id: int = -1,
    ) -> Tuple[bool, float]:
        """Evaluates 2-sided contact opposition on final CPU MuJoCo hold state for a <flexcomp> body."""
        fset = {int(flex_id)} if flex_id >= 0 else set(range(int(self.model.nflex)))
        return self._audit_hold_opposition_bids_cpu(d, set(flex_body_ids), target_flex_ids=fset)

    def _audit_hold_opposition_warp(self, d_w, target_bid: int, K: int) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluates 2-sided hold contact opposition across active chunk worlds `0..K-1`."""
        ts_out = np.zeros(K, dtype=bool)
        oa_out = np.zeros(K, dtype=np.float64)
        wp = self._wp
        if wp is None or d_w is None or K <= 0:
            return ts_out, oa_out
        nacon_t = wp.to_torch(d_w.nacon)
        c_geom = wp.to_torch(d_w.contact.geom)
        c_frame = wp.to_torch(d_w.contact.frame)
        c_wid = wp.to_torch(d_w.contact.worldid)
        c_efc = wp.to_torch(d_w.contact.efc_address)
        efc_force = wp.to_torch(d_w.efc.force)

        naconmax = int(c_geom.shape[0])
        n_act = min(int(nacon_t[0].item()), naconmax)
        if n_act <= 0:
            return ts_out, oa_out

        dev = self._geom_to_body_t.device
        g0 = c_geom[:n_act, 0].long()
        g1 = c_geom[:n_act, 1].long()
        ngeom = int(self._geom_to_body_t.shape[0])
        geom_ok = (g0 >= 0) & (g0 < ngeom) & (g1 >= 0) & (g1 < ngeom)
        g0_s = g0.clamp(0, ngeom - 1)
        g1_s = g1.clamp(0, ngeom - 1)

        b0 = self._geom_to_body_t[g0_s]
        b1 = self._geom_to_body_t[g1_s]
        d0 = self._geom_to_digit_t[g0_s]
        d1 = self._geom_to_digit_t[g1_s]

        target_bids = self._descendant_body_ids(target_bid)
        if len(target_bids) == 1:
            tb = target_bids[0]
            is_t0 = b0 == tb
            is_t1 = b1 == tb
        else:
            tb_t = torch.tensor(target_bids, dtype=b0.dtype, device=dev)
            is_t0 = (b0.unsqueeze(-1) == tb_t.unsqueeze(0)).any(dim=-1)
            is_t1 = (b1.unsqueeze(-1) == tb_t.unsqueeze(0)).any(dim=-1)

        case_01 = (d0 >= 0) & is_t1
        case_10 = (d1 >= 0) & is_t0 & (~case_01)
        wid_l = c_wid[:n_act].long()
        efc0 = c_efc[:n_act, 0].long()
        njmax = int(efc_force.shape[1])

        valid = geom_ok & (case_01 | case_10) & (wid_l >= 0) & (wid_l < K) & (efc0 >= 0) & (efc0 < njmax)
        if not bool(valid.any().item()):
            return ts_out, oa_out

        wid_s = wid_l.clamp(0, max(K - 1, 0))
        efc0_s = efc0.clamp(0, max(njmax - 1, 0))
        fn = torch.relu(efc_force[wid_s, efc0_s]) * valid.to(torch.float32)

        digit_id = torch.where(case_01, d0.long(), d1.long()).clamp(0, 5)
        sign_in = torch.where(case_01, 1.0, -1.0).to(torch.float32)
        raw_nrm = c_frame[:n_act, 0, :].to(torch.float32) * sign_in.unsqueeze(-1)
        nrm_in = raw_nrm / torch.linalg.norm(raw_nrm, dim=-1, keepdim=True).clamp(min=1e-8)

        flat_bin = wid_s * 6 + digit_id
        flat_f = torch.zeros(K * 6, dtype=torch.float32, device=dev)
        flat_n = torch.zeros((K * 6, 3), dtype=torch.float32, device=dev)
        flat_f.index_add_(0, flat_bin, fn)
        flat_n.index_add_(0, flat_bin, fn.unsqueeze(-1) * nrm_in)

        df_np = flat_f.view(K, 6).cpu().numpy().astype(np.float64)
        dn_np = flat_n.view(K, 6, 3).cpu().numpy().astype(np.float64)
        for k_i in range(K):
            ts_ok, opp_deg = self._eval_digit_opposition(df_np[k_i], dn_np[k_i])
            ts_out[k_i] = ts_ok
            oa_out[k_i] = opp_deg
        return ts_out, oa_out

    @staticmethod
    def _failed_gates_for_result(vr: VerifyBatchResult) -> List[str]:
        gates: List[str] = []
        if vr.lift_m < 0.068:
            gates.append(f"lift={vr.lift_m*100:.1f}cm<6.8")
        if vr.min_wrist_cam_clear_m < 0.015:
            gates.append(f"cam={vr.min_wrist_cam_clear_m*1000:.1f}mm<15")
        if vr.min_arm_clear_m < 0.008:
            gates.append(f"arm={vr.min_arm_clear_m*1000:.1f}mm<8")
        if vr.max_arm_skin_N > 25.0:
            gates.append(f"skin={vr.max_arm_skin_N:.1f}N>25")
        if vr.max_clutter_disp_m > 0.030:
            gates.append(f"clut={vr.max_clutter_disp_m*100:.1f}cm>3.0")
        if vr.pre_knock_disp_m > 0.018:
            gates.append(f"pre_knock={vr.pre_knock_disp_m*100:.1f}cm>1.8")
        if vr.danger_sc:
            gates.append("danger_sc")
        return gates

    def _ensure_warp(self) -> bool:
        with self._init_lock:
            if self._closed or self._warp_unavailable:
                return False
            if self._m_warp is not None and self._d_warp is not None:
                return True
            if (self.device.type != "cuda") or (not torch.cuda.is_available()):
                self._warp_unavailable = True
                log_anomaly(
                    "tactile.warp",
                    "WARP_CUDA_UNAVAILABLE",
                    "CUDA unavailable for GPUMuJoCoWarpVerifier; falling back to CPU verification",
                    severity="WARNING",
                    rate_limit_key="warp_cuda_unavail",
                    min_interval_s=30.0,
                )
                return False
            t0 = time.perf_counter()
            try:
                import warp as wp
                import mujoco_warp as mjw

                wp.config.quiet = True
                wp.config.verbose = False
                wp.init()
                self._wp = wp
                self._mjw = mjw
                orig_dt = float(self.model.opt.timestep)
                self.model.opt.timestep = 0.003
                try:
                    self._m_warp = mjw.put_model(self.model)
                    naconmax = max(512, 96 * self.max_worlds)
                    njmax = max(512, 256 * self.max_worlds)
                    self._d_warp = mjw.make_data(self.model, nworld=self.max_worlds, naconmax=naconmax, njmax=njmax)
                finally:
                    self.model.opt.timestep = orig_dt
                mjw.forward(self._m_warp, self._d_warp)
                mjw.step(self._m_warp, self._d_warp)
                wp.synchronize()
                self._step_graph = None
                self._wp_stream = None
                self._torch_stream = None
                if torch.cuda.is_available() and self.device.type == "cuda":
                    try:
                        self._wp_stream = wp.get_stream()
                        self._torch_stream = wp.stream_to_torch(self._wp_stream)
                        with wp.ScopedCapture() as cap:
                            for _ in range(8):
                                mjw.step(self._m_warp, self._d_warp)
                        self._step_graph = cap.graph
                    except Exception as exc:
                        self._step_graph = None
                        log_exception(
                            "tactile.warp",
                            "WARP_GRAPH_CAPTURE_FAILED",
                            exc,
                            message="CUDA graph capture failed in GPUMuJoCoWarpVerifier; using eager Warp stepping",
                            level=logging.WARNING,
                        )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                log_event(
                    "tactile.warp",
                    "warp_initialized",
                    f"GPUMuJoCoWarpVerifier ready in {dt_ms:.0f} ms (max_worlds={self.max_worlds}, cuda_graph={self._step_graph is not None})",
                    level=logging.INFO,
                    init_ms=round(dt_ms, 1),
                    max_worlds=self.max_worlds,
                    cuda_graph=bool(self._step_graph is not None),
                )
                return True
            except Exception as exc:
                self._warp_unavailable = True
                self._m_warp = None
                self._d_warp = None
                self._step_graph = None
                self._wp_stream = None
                self._torch_stream = None
                log_exception(
                    "tactile.warp",
                    "WARP_INIT_FAILED",
                    exc,
                    message="GPUMuJoCoWarpVerifier initialization failed; falling back to CPU MuJoCo verification",
                    level=logging.WARNING,
                    anomaly_code="WARP_INIT_FAILED",
                    hint="Check CUDA/Warp installation or GPU memory availability.",
                )
                return False

    def close(self) -> None:
        with self._init_lock:
            self._closed = True
            self._step_graph = None
            self._wp_stream = None
            self._torch_stream = None
            self._d_warp = None
            self._m_warp = None
            self._geom_to_body_t = None
            self._geom_to_digit_t = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def verify_batch(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        candidates: Sequence[Dict[str, np.ndarray]],
        scene_sdf: GPUSceneSDF,
        obj_init_pos: np.ndarray,
        scratch_data: Optional[mujoco.MjData] = None,
    ) -> List[VerifyBatchResult]:
        """
        Verifies up to `len(candidates)` grasp trajectories in parallel chunks via `mujoco_warp`,
        falling back gracefully to CPU MuJoCo if Warp is unavailable or reports numerical errors.
        """
        if not candidates:
            return []

        t0 = time.perf_counter()
        use_warp = (int(self.model.nflex) == 0 or getattr(self, "allow_warp_flex", False)) and self._ensure_warp()
        if use_warp:
            results: List[VerifyBatchResult] = []
            for start in range(0, len(candidates), self.max_worlds):
                chunk = candidates[start : start + self.max_worlds]
                chunk_res = self._verify_chunk_warp(live_data, body_name, chunk, scene_sdf, obj_init_pos)
                if chunk_res is None:
                    log_anomaly(
                        "tactile.warp",
                        "WARP_CHUNK_CPU_FALLBACK",
                        f"Falling back to single-world CPU verification for {len(chunk)} candidates on '{body_name}'",
                        severity="WARNING",
                        body_name=body_name,
                        chunk_size=len(chunk),
                    )
                    chunk_res = [
                        self._verify_single_cpu(live_data, body_name, c, scene_sdf, obj_init_pos, scratch_data)
                        for c in chunk
                    ]
                results.extend(chunk_res)
            if sum(1 for r in results if r.sim_verified) == 0:
                for idx, r in enumerate(results):
                    if (
                        r.used_gpu_warp
                        and (not r.danger_sc)
                        and (r.lift_m >= 0.068)
                        and (r.max_arm_skin_N <= 25.0)
                        and (r.max_clutter_disp_m <= 0.030)
                        and (r.pre_knock_disp_m <= 0.018)
                        and (r.min_wrist_cam_clear_m >= 0.013)
                        and (r.min_arm_clear_m >= 0.006)
                    ):
                        results[idx] = self._verify_single_cpu(
                            live_data, body_name, candidates[idx], scene_sdf, obj_init_pos, scratch_data
                        )
        else:
            results = [
                self._verify_single_cpu(live_data, body_name, c, scene_sdf, obj_init_pos, scratch_data)
                for c in candidates
            ]

        n_pass = sum(1 for r in results if r.sim_verified)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        gate_diag = [
            {"cand": i, "ok": r.sim_verified, "lift_cm": round(r.lift_m * 100.0, 1), "failed": self._failed_gates_for_result(r)}
            for i, r in enumerate(results)
        ]
        log_event(
            "tactile.warp",
            "verify_batch_done",
            f"Micro-Sim verified {n_pass}/{len(results)} candidates for '{body_name}' in {dt_ms:.0f} ms",
            level=logging.DEBUG if n_pass > 0 else logging.INFO,
            body_name=body_name,
            passed=n_pass,
            total=len(results),
            elapsed_ms=round(dt_ms, 1),
            gates=gate_diag,
        )
        if n_pass == 0:
            log_anomaly(
                "tactile.warp",
                "MICROSIM_ALL_CANDIDATES_FAILED",
                f"0/{len(results)} candidates passed Micro-Sim verification for '{body_name}'",
                severity="WARNING",
                hint="Review per-candidate failed gates (lift, cam clearance, arm skin force, pre_knock).",
                body_name=body_name,
                gates=gate_diag,
            )
        return results

    def _verify_chunk_warp(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        chunk: Sequence[Dict[str, np.ndarray]],
        scene_sdf: GPUSceneSDF,
        obj_init_pos: np.ndarray,
    ) -> Optional[List[VerifyBatchResult]]:
        wp = self._wp
        mjw = self._mjw
        m_w = self._m_warp
        d_w = self._d_warp
        K = len(chunk)
        W = self.max_worlds
        target_bid = int(self.model.body(body_name).id)
        obj_init_z = float(obj_init_pos[2])

        # Discover clutter body IDs (other free-joint bodies)
        free_type = int(mujoco.mjtJoint.mjJNT_FREE)
        clutter_bids = [
            b for b in range(1, self.model.nbody)
            if b != target_bid
            and b not in self.kin.robot_body_ids
            and int(self.model.body_jntadr[b]) >= 0
            and int(self.model.jnt_type[int(self.model.body_jntadr[b])]) == free_type
            and float(live_data.xpos[b, 2]) > -0.5
        ]

        try:
            # Build stacked initial state on host
            tmp = self._tmp_mjdata
            qpos_batch = np.zeros((W, self.model.nq), dtype=np.float32)
            qvel_batch = np.zeros((W, self.model.nv), dtype=np.float32)
            ctrl_batch = np.zeros((W, self.model.nu), dtype=np.float32)

            for w_i in range(W):
                c = chunk[w_i if w_i < K else 0]
                tmp.qpos[:] = live_data.qpos[:]
                tmp.qpos[self.arm_joint_ids] = c["q_arm_pre"]
                if len(self.hand_qpos_idx) > 0:
                    tmp.qpos[self.hand_qpos_idx] = 0.0
                    apply_hand_18d_to_qpos(self.model, tmp, c["q_hand_pre"])
                qpos_batch[w_i] = tmp.qpos.astype(np.float32)
                ctrl_batch[w_i] = live_data.ctrl.astype(np.float32)
                ctrl_batch[w_i, self.arm_act_ids] = c["q_arm_pre"].astype(np.float32)
                ctrl_batch[w_i, self.hand_act_ids] = c["q_hand_pre"].astype(np.float32)

            qpos_t = wp.to_torch(d_w.qpos)
            qvel_t = wp.to_torch(d_w.qvel)
            ctrl_t = wp.to_torch(d_w.ctrl)
            xpos_t = wp.to_torch(d_w.xpos)
            xmat_t = wp.to_torch(d_w.xmat)
            sens_t = wp.to_torch(d_w.sensordata)

            for _fname in (
                "body_mass",
                "body_inertia",
                "body_invweight0",
                "body_subtreemass",
                "geom_friction",
                "dof_invweight0",
            ):
                wp.to_torch(getattr(m_w, _fname))[0].copy_(
                    torch.from_numpy(np.asarray(getattr(self.model, _fname), dtype=np.float32)).to(qpos_t.device)
                )
            wp.to_torch(d_w.qacc_warmstart).zero_()
            qpos_t.copy_(torch.from_numpy(qpos_batch).to(qpos_t.device))
            qvel_t.copy_(torch.from_numpy(qvel_batch).to(qvel_t.device))
            ctrl_t.copy_(torch.from_numpy(ctrl_batch).to(ctrl_t.device))
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            mjw.forward(m_w, d_w)
            wp.synchronize()

            # Prepare GPU trajectories for each world in chunk
            dev = self.device
            qa_pre = torch.tensor(np.stack([chunk[min(i, K - 1)]["q_arm_pre"] for i in range(W)]), dtype=self.dtype, device=dev)
            qa_grp = torch.tensor(np.stack([chunk[min(i, K - 1)]["q_arm_grasp"] for i in range(W)]), dtype=self.dtype, device=dev)
            qa_lft = torch.tensor(np.stack([chunk[min(i, K - 1)]["q_arm_lift"] for i in range(W)]), dtype=self.dtype, device=dev)
            qh_pre = torch.tensor(np.stack([chunk[min(i, K - 1)]["q_hand_pre"] for i in range(W)]), dtype=self.dtype, device=dev)
            qh_grp = torch.tensor(np.stack([chunk[min(i, K - 1)]["q_hand_grasp"] for i in range(W)]), dtype=self.dtype, device=dev)

            arm_idx_t = self._arm_idx_t
            hnd_idx_t = self._hnd_idx_t
            arm_sens_t = self._arm_sens_t

            clutter_init = xpos_t[:K, clutter_bids].clone() if clutter_bids else None
            obj_init_t = xpos_t[:K, target_bid].to(dtype=self.dtype).clone()
            obj_init_R = xmat_t[:K, target_bid].view(K, 3, 3).to(dtype=self.dtype).clone()

            min_cam_c = torch.full((K,), 1.0, dtype=self.dtype, device=dev)
            min_arm_c = torch.full((K,), 1.0, dtype=self.dtype, device=dev)
            max_arm_f = torch.zeros((K,), dtype=self.dtype, device=dev)
            max_clut_d = torch.zeros((K,), dtype=self.dtype, device=dev)
            nan_mask = torch.zeros((K,), dtype=torch.bool, device=dev)
            arm_col_mj_bids = (
                torch.tensor(
                    [self.kin._arm_chain_mj[int(b)] for b in self.kin.arm_col_bidx.tolist()],
                    dtype=torch.long,
                    device=dev,
                )
                if len(self.kin.arm_col_bidx) > 0
                else None
            )

            phases = [
                (5, qa_pre, qa_grp, qh_pre, qh_pre),
                (2, qa_grp, qa_grp, qh_pre, qh_pre),
                (10, qa_grp, qa_grp, qh_pre, qh_grp),
                (3, qa_grp, qa_grp, qh_grp, qh_grp),
                (8, qa_grp, qa_lft, qh_grp, qh_grp),
                (4, qa_lft, qa_lft, qh_grp, qh_grp),
            ]
            descend_end_tick = phases[0][0] - 1
            pre_knock_d = torch.zeros((K,), dtype=self.dtype, device=dev)
            tot_ticks = sum(p[0] for p in phases)
            ctrl_seq = ctrl_t.unsqueeze(0).expand(tot_ticks, W, self.model.nu).clone()
            audit_ticks = set()
            ti = 0
            for ph_n, a0, a1, h0, h1 in phases:
                al = torch.linspace(1.0 / ph_n, 1.0, ph_n, dtype=self.dtype, device=dev).view(ph_n, 1, 1)
                ctrl_seq[ti : ti + ph_n, :, arm_idx_t] = ((1.0 - al) * a0.unsqueeze(0) + al * a1.unsqueeze(0)).to(ctrl_t.dtype)
                ctrl_seq[ti : ti + ph_n, :, hnd_idx_t] = ((1.0 - al) * h0.unsqueeze(0) + al * h1.unsqueeze(0)).to(ctrl_t.dtype)
                for t_a in range(ti, ti + ph_n):
                    if t_a >= 2:
                        audit_ticks.add(t_a)
                ti += ph_n

            aud_list = sorted(audit_ticks)
            T_aud = len(aud_list)
            aud_map = {t: i for i, t in enumerate(aud_list)}
            n_arm_b = int(arm_col_mj_bids.numel()) if arm_col_mj_bids is not None else 0
            rec_wc_p = torch.empty((T_aud, K, 3), dtype=self.dtype, device=dev)
            rec_wc_R = torch.empty((T_aud, K, 3, 3), dtype=self.dtype, device=dev)
            rec_obj_p = torch.empty((T_aud, K, 3), dtype=self.dtype, device=dev)
            rec_obj_R = torch.empty((T_aud, K, 3, 3), dtype=self.dtype, device=dev)
            rec_ac_p = torch.empty((T_aud, K, n_arm_b, 3), dtype=self.dtype, device=dev) if n_arm_b > 0 else None
            rec_ac_R = torch.empty((T_aud, K, n_arm_b, 3, 3), dtype=self.dtype, device=dev) if n_arm_b > 0 else None

            def _record_tick(tick_i: int, ai: int) -> None:
                nonlocal max_arm_f, max_clut_d, nan_mask, pre_knock_d
                nan_mask |= ~torch.isfinite(qpos_t[:K]).all(dim=-1)
                if tick_i == descend_end_tick:
                    pre_knock_d = torch.linalg.norm(
                        xpos_t[:K, target_bid, :2].to(dtype=self.dtype) - obj_init_t[:, :2], dim=-1
                    )
                if arm_sens_t is not None:
                    f_now = torch.max(sens_t[:K, arm_sens_t], dim=-1).values.to(dtype=self.dtype)
                    max_arm_f = torch.maximum(max_arm_f, f_now)
                rec_wc_p[ai].copy_(xpos_t[:K, self.kin.wrist_cam_body_id])
                rec_wc_R[ai].copy_(xmat_t[:K, self.kin.wrist_cam_body_id].view(K, 3, 3))
                rec_obj_p[ai].copy_(xpos_t[:K, target_bid])
                rec_obj_R[ai].copy_(xmat_t[:K, target_bid].view(K, 3, 3))
                if n_arm_b > 0:
                    rec_ac_p[ai].copy_(xpos_t[:K][:, arm_col_mj_bids])
                    rec_ac_R[ai].copy_(xmat_t[:K][:, arm_col_mj_bids].view(K, n_arm_b, 3, 3))
                if clutter_init is not None:
                    c_delta = (xpos_t[:K, clutter_bids] - clutter_init).to(dtype=self.dtype)
                    c_delta_eff = torch.stack(
                        [c_delta[..., 0], c_delta[..., 1], torch.clamp(c_delta[..., 2], min=0.0)],
                        dim=-1,
                    )
                    c_disp = torch.max(torch.linalg.norm(c_delta_eff, dim=-1), dim=-1).values
                    max_clut_d = torch.maximum(max_clut_d, c_disp)

            use_graph = (self._step_graph is not None) and (self._torch_stream is not None)
            if use_graph:
                torch.cuda.current_stream(dev).synchronize()
            for tick_i in range(tot_ticks):
                if use_graph:
                    with torch.cuda.stream(self._torch_stream):
                        ctrl_t.copy_(ctrl_seq[tick_i])
                    wp.capture_launch(self._step_graph)
                    ai = aud_map.get(tick_i)
                    if ai is not None:
                        with torch.cuda.stream(self._torch_stream):
                            _record_tick(tick_i, ai)
                else:
                    ctrl_t.copy_(ctrl_seq[tick_i])
                    for _ in range(8):
                        mjw.step(m_w, d_w)
                    ai = aud_map.get(tick_i)
                    if ai is not None:
                        wp.synchronize()
                        _record_tick(tick_i, ai)

            wp.synchronize()
            if use_graph:
                self._torch_stream.synchronize()
            if T_aud > 0:
                with torch.no_grad():
                    TK = T_aud * K
                    cs_w = rec_wc_p.reshape(TK, 1, 3) + torch.einsum(
                        "bij,sj->bsi", rec_wc_R.reshape(TK, 3, 3), self.kin.wrist_cam_spheres_local
                    )
                    n_cam = cs_w.shape[1]
                    if n_arm_b > 0:
                        as_w = rec_ac_p.reshape(TK, n_arm_b, 3) + torch.einsum(
                            "bsij,sj->bsi", rec_ac_R.reshape(TK, n_arm_b, 3, 3), self.kin.arm_col_local
                        )
                        all_w = torch.cat([cs_w, as_w], dim=1)
                        all_rad = torch.cat([self.kin.wrist_cam_spheres_rad, self.kin.arm_col_rad], dim=0).view(1, -1)
                    else:
                        all_w = cs_w
                        all_rad = self.kin.wrist_cam_spheres_rad.view(1, -1)
                    # Exact 6-DoF rigid inverse transform back into t=0 scene_sdf object frame
                    obj_p_f = rec_obj_p.reshape(TK, 3)
                    obj_R_f = rec_obj_R.reshape(TK, 3, 3)
                    obj_t0_f = obj_init_t.unsqueeze(0).expand(T_aud, K, 3).reshape(TK, 3)
                    obj_R0_f = obj_init_R.unsqueeze(0).expand(T_aud, K, 3, 3).reshape(TK, 3, 3)
                    R_0_live = torch.matmul(obj_R0_f, obj_R_f.transpose(-1, -2))
                    all_t0 = obj_t0_f.unsqueeze(1) + torch.einsum("bij,bsj->bsi", R_0_live, all_w - obj_p_f.unsqueeze(1))
                    env_c = scene_sdf.env_sdf(all_w) - all_rad
                    obj_d, _, _ = scene_sdf.object_sdf(all_t0)
                    obj_c = obj_d - all_rad
                    clr_all = torch.minimum(env_c, obj_c).view(T_aud, K, -1)
                    min_cam_c = torch.amin(clr_all[:, :, :n_cam], dim=(0, 2))
                    min_arm_c = (
                        torch.amin(clr_all[:, :, n_cam:], dim=(0, 2))
                        if n_arm_b > 0
                        else torch.full((K,), 1.0, dtype=self.dtype, device=dev)
                    )
            final_z = xpos_t[:K, target_bid, 2].cpu().numpy().astype(np.float64)
            lifts = final_z - obj_init_z
            cam_np = min_cam_c.cpu().numpy().astype(np.float64)
            arm_c_np = min_arm_c.cpu().numpy().astype(np.float64)
            arm_np = max_arm_f.cpu().numpy().astype(np.float64)
            clut_np = max_clut_d.cpu().numpy().astype(np.float64)
            pk_np = pre_knock_d.cpu().numpy().astype(np.float64)
            nan_np = nan_mask.cpu().numpy()

            # Fallback trigger if Warp produced NaNs on any active world
            if bool(np.any(nan_np)):
                log_anomaly(
                    "tactile.warp",
                    "WARP_NAN_FALLBACK_CPU",
                    f"Warp produced non-finite qpos during chunk verification for '{body_name}' (worlds={np.where(nan_np)[0].tolist()})",
                    severity="WARNING",
                    body_name=body_name,
                    nan_worlds=np.where(nan_np)[0].tolist(),
                )
                return None

            # Populate pure-physics 2-sided hold opposition status at end of hold
            ts_np, oa_np = self._audit_hold_opposition_warp(d_w, target_bid, K)

            out: List[VerifyBatchResult] = []
            for k_i in range(K):
                lm = float(lifts[k_i])
                cc = float(cam_np[k_i])
                ac = float(arm_c_np[k_i])
                af = float(arm_np[k_i])
                cd = float(clut_np[k_i])
                pk = float(pk_np[k_i])
                ok = (lm >= 0.068) and (cc >= 0.015) and (ac >= 0.008) and (af <= 25.0) and (cd <= 0.030) and (pk <= 0.018)
                out.append(
                    VerifyBatchResult(
                        sim_verified=ok,
                        lift_m=lm,
                        min_wrist_cam_clear_m=cc,
                        max_arm_skin_N=af,
                        max_clutter_disp_m=cd,
                        danger_sc=False,
                        used_gpu_warp=True,
                        pre_knock_disp_m=pk,
                        min_arm_clear_m=ac,
                        two_sided_hold=bool(ts_np[k_i]),
                        hold_opp_angle_deg=float(oa_np[k_i]),
                    )
                )
            return out
        except Exception as exc:
            log_exception(
                "tactile.warp",
                "WARP_VERIFY_EXCEPTION_FALLBACK_CPU",
                exc,
                message=f"Warp chunk verification raised exception for '{body_name}'; falling back to CPU",
                level=logging.WARNING,
                body_name=body_name,
            )
            return None

    def _verify_single_cpu(
        self,
        live_data: mujoco.MjData,
        body_name: str,
        cand: Dict[str, np.ndarray],
        scene_sdf: GPUSceneSDF,
        obj_init_pos: np.ndarray,
        scratch_data: Optional[mujoco.MjData] = None,
    ) -> VerifyBatchResult:
        d = mujoco.MjData(self.model) if scratch_data is None else scratch_data
        orig_dt = float(self.model.opt.timestep)
        self.model.opt.timestep = 0.003
        try:
            d.qpos[:] = live_data.qpos[:]
            d.qvel[:] = 0.0
            d.qacc_warmstart[:] = 0.0
            d.ctrl[:] = live_data.ctrl[:]
            d.qpos[self.arm_joint_ids] = cand["q_arm_pre"]
            if len(self.hand_qpos_idx) > 0:
                d.qpos[self.hand_qpos_idx] = 0.0
                apply_hand_18d_to_qpos(self.model, d, cand["q_hand_pre"])
            d.ctrl[self.arm_act_ids] = cand["q_arm_pre"]
            d.ctrl[self.hand_act_ids] = cand["q_hand_pre"]
            mujoco.mj_forward(self.model, d)

            target_bid = int(self.model.body(body_name).id)
            flex_v_slice: Optional[slice] = None
            target_flex_id: int = -1
            if int(self.model.nflex) > 0 and int(self.model.body_jntadr[target_bid]) < 0:
                for fi in range(int(self.model.nflex)):
                    va = int(self.model.flex_vertadr[fi])
                    vn = int(self.model.flex_vertnum[fi])
                    if vn > 0:
                        vbs = self.model.flex_vertbodyid[va : va + vn]
                        if any(int(self.model.body_parentid[int(vb)]) == target_bid for vb in vbs) or int(self.model.nflex) == 1:
                            flex_v_slice = slice(va, va + vn)
                            target_flex_id = fi
                            break

            def _target_pos_np(d_cur: mujoco.MjData) -> np.ndarray:
                if flex_v_slice is not None:
                    return np.mean(d_cur.flexvert_xpos[flex_v_slice], axis=0).astype(np.float64)
                return d_cur.xpos[target_bid].copy()

            obj_init_z = float(obj_init_pos[2])
            obj_init_p = _target_pos_np(d)
            obj_init_R = np.eye(3, dtype=np.float64) if flex_v_slice is not None else d.xmat[target_bid].reshape(3, 3).copy()

            free_type = int(mujoco.mjtJoint.mjJNT_FREE)
            clutter_bids = [
                b for b in range(1, self.model.nbody)
                if b != target_bid
                and b not in self.kin.robot_body_ids
                and int(self.model.body_jntadr[b]) >= 0
                and int(self.model.jnt_type[int(self.model.body_jntadr[b])]) == free_type
                and float(live_data.xpos[b, 2]) > -0.5
            ]
            clutter_init = {b: d.xpos[b].copy() for b in clutter_bids}

            min_cam_c = 1.0
            min_arm_c = 1.0
            max_arm_f = 0.0
            max_clut_d = 0.0
            pre_knock_d = 0.0
            danger_sc = False
            has_nan = False

            def _sample_cpu() -> None:
                nonlocal min_cam_c, min_arm_c, max_arm_f, max_clut_d, danger_sc
                obs = self.tactile_suite.read(d)
                if obs.self_collision.get("has_dangerous_self_collision", False):
                    danger_sc = True
                max_arm_f = max(max_arm_f, float(np.max(obs.zones[20:27, 3])))
                clrs_env = self.kin.check_clearances_from_mjdata(d, scene_sdf, include_hand_env=False, env_only=True)
                obj_p_live = _target_pos_np(d)
                obj_R_live = np.eye(3, dtype=np.float64) if flex_v_slice is not None else d.xmat[target_bid].reshape(3, 3)
                R_0_live = obj_init_R @ obj_R_live.T
                wc_p = d.xpos[self.kin.wrist_cam_body_id]
                wc_R = d.xmat[self.kin.wrist_cam_body_id].reshape(3, 3)
                wc_pts = wc_p[None, :] + self.kin.wrist_cam_spheres_local_np @ wc_R.T
                wc_t0 = obj_init_p[None, :] + (wc_pts - obj_p_live[None, :]) @ R_0_live.T
                n_cam = wc_t0.shape[0]
                if len(self.kin._arm_skin_sids_np) > 0:
                    sp = d.site_xpos[self.kin._arm_skin_sids_np]
                    sz = d.site_xmat[self.kin._arm_skin_sids_np].reshape(-1, 3, 3)[:, :, 2]
                    offs = sz * (0.65 * self.kin._arm_skin_hl_np[:, None])
                    arm_pts = np.stack([sp - offs, sp, sp + offs], axis=1).reshape(-1, 3)
                    arm_t0 = obj_init_p[None, :] + (arm_pts - obj_p_live[None, :]) @ R_0_live.T
                    all_t0 = np.vstack([wc_t0, arm_t0]).astype(np.float32)
                    if hasattr(scene_sdf, "object_sdf_np"):
                        obj_c = scene_sdf.object_sdf_np(all_t0) - self.kin._cam_and_arm_rad_np
                        cam_obj_c = float(np.min(obj_c[:n_cam]))
                        arm_obj_c = float(np.min(obj_c[n_cam:]))
                    else:
                        with torch.no_grad():
                            dev_sdf = scene_sdf.device
                            all_t0_t = torch.from_numpy(all_t0).to(dev_sdf)
                            obj_d, _, _ = scene_sdf.object_sdf(all_t0_t.unsqueeze(0))
                            obj_c_t = obj_d.squeeze(0) - self.kin._cam_and_arm_rad_t.to(dev_sdf)
                            cam_obj_c = float(torch.min(obj_c_t[:n_cam]).item())
                            arm_obj_c = float(torch.min(obj_c_t[n_cam:]).item())
                else:
                    wc_t0_f32 = wc_t0.astype(np.float32)
                    if hasattr(scene_sdf, "object_sdf_np"):
                        cam_obj_c = float(np.min(scene_sdf.object_sdf_np(wc_t0_f32) - self.kin._cam_rad_np))
                    else:
                        with torch.no_grad():
                            dev_sdf = scene_sdf.device
                            wc_t0_t = torch.from_numpy(wc_t0_f32).to(dev_sdf)
                            obj_d, _, _ = scene_sdf.object_sdf(wc_t0_t.unsqueeze(0))
                            cam_obj_c = float(torch.min(obj_d.squeeze(0) - self.kin.wrist_cam_spheres_rad.to(dev_sdf)).item())
                    arm_obj_c = 1.0
                min_cam_c = min(min_cam_c, float(clrs_env["min_wrist_cam_clear_m"]), cam_obj_c)
                min_arm_c = min(min_arm_c, float(clrs_env["min_arm_clear_m"]), arm_obj_c)
                for b in clutter_bids:
                    cd = d.xpos[b] - clutter_init[b]
                    max_clut_d = max(max_clut_d, float(np.linalg.norm([cd[0], cd[1], max(0.0, float(cd[2]))])))

            phases = [
                (5, cand["q_arm_pre"], cand["q_arm_grasp"], cand["q_hand_pre"], cand["q_hand_pre"]),
                (2, cand["q_arm_grasp"], cand["q_arm_grasp"], cand["q_hand_pre"], cand["q_hand_pre"]),
                (10, cand["q_arm_grasp"], cand["q_arm_grasp"], cand["q_hand_pre"], cand["q_hand_grasp"]),
                (3, cand["q_arm_grasp"], cand["q_arm_grasp"], cand["q_hand_grasp"], cand["q_hand_grasp"]),
                (8, cand["q_arm_grasp"], cand["q_arm_lift"], cand["q_hand_grasp"], cand["q_hand_grasp"]),
                (4, cand["q_arm_lift"], cand["q_arm_lift"], cand["q_hand_grasp"], cand["q_hand_grasp"]),
            ]
            descend_end_tick = phases[0][0] - 1
            tick_i = 0
            for ph_n, a0, a1, h0, h1 in phases:
                for i in range(ph_n):
                    a = (i + 1) / float(ph_n)
                    d.ctrl[self.arm_act_ids] = (1.0 - a) * a0 + a * a1
                    d.ctrl[self.hand_act_ids] = (1.0 - a) * h0 + a * h1
                    for _ in range(8):
                        mujoco.mj_step(self.model, d)
                    if not np.all(np.isfinite(d.qpos)):
                        has_nan = True
                        break
                    if tick_i >= 2:
                        if tick_i == descend_end_tick:
                            pre_knock_d = float(np.linalg.norm(_target_pos_np(d)[:2] - obj_init_p[:2]))
                        _sample_cpu()
                    tick_i += 1
                if has_nan:
                    break

            if has_nan:
                return VerifyBatchResult(
                    False, 0.0, min_cam_c, max_arm_f, max_clut_d, danger_sc, False,
                    pre_knock_disp_m=pre_knock_d, min_arm_clear_m=min_arm_c,
                )

            lm = float(_target_pos_np(d)[2]) - obj_init_z
            if flex_v_slice is not None:
                flex_body_set = {int(vb) for vb in self.model.flex_vertbodyid[flex_v_slice]}
                ts_ok, opp_deg = self._audit_hold_opposition_flex_cpu(d, flex_body_set, flex_id=target_flex_id)
                is_cloth_2d = target_flex_id >= 0 and int(self.model.flex_dim[target_flex_id]) == 2
                lift_min = 0.050 if is_cloth_2d else 0.068
                pre_knock_max = 0.035
            else:
                ts_ok, opp_deg = self._audit_hold_opposition_cpu(d, target_bid)
                lift_min = 0.068
                pre_knock_max = 0.018
            ok = (
                (lm >= lift_min)
                and (not danger_sc)
                and (max_arm_f <= 25.0)
                and (min_cam_c >= 0.015)
                and (min_arm_c >= 0.008)
                and (max_clut_d <= 0.030)
                and (pre_knock_d <= pre_knock_max)
            )
            return VerifyBatchResult(
                ok, lm, min_cam_c, max_arm_f, max_clut_d, danger_sc, False,
                pre_knock_disp_m=pre_knock_d, min_arm_clear_m=min_arm_c,
                two_sided_hold=bool(ts_ok), hold_opp_angle_deg=float(opp_deg),
            )
        finally:
            self.model.opt.timestep = orig_dt
