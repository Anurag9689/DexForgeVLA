"""
CLI Runner for Low-Rank EGGROLL Self-Learning of the Hybrid Tactile Brain.

Evaluates a population of +/- mirror weight perturbations in GPU-parallel
`mujoco_warp` chunks (`W=8` locally on RTX 3050, scalable to `W=64..256` on cloud L4/A100),
supports all 17 objects across Pick, Place, and Push skills, Spot-preemption checkpoint
recovery (`--resume-state`), and atomic metrics persistence.
"""

import argparse
import json
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from diagnostics.verbose_logger import init_logging, log_anomaly, log_event
from evolution.eggroll import EggrollOptimizer
from evolution.replay_pool import HardCasePool
from evolution.tactile_engine import PhaseTactileConfig, PhaseTactileNeuralEngine
from evolution.warp_es_env import WarpEvolutionEnv
from grabability.vector_fields import ALL_17_STRESS_OBJECTS


def _resolve_objects(objects: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for item in objects:
        tok = str(item).strip()
        if not tok:
            continue
        if tok.lower() == "all":
            for obj_n in ALL_17_STRESS_OBJECTS:
                if obj_n not in out:
                    out.append(obj_n)
        elif tok not in out:
            out.append(tok)
    if not out:
        return ("pen", "sphere_small", "cylinder_slender")
    return tuple(out)


def _default_latest_path(checkpoint_path: str) -> str:
    root, ext = os.path.splitext(checkpoint_path)
    return f"{root}_latest{ext or '.pt'}"


def _safe_round(val: Any, ndigits: int = 4) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def compute_validation_selection_score(
    pass_rate: float,
    mean_fitness: float,
    fake_lifts: int,
    fake_penalty_per_lift: float = 0.006,
) -> Tuple[float, float]:
    """Returns `(effective_pass_score, mean_fitness)` where each fake lift deducts 0.6 pp."""
    eff_pass = float(pass_rate) - float(fake_penalty_per_lift) * float(max(0, int(fake_lifts)))
    return eff_pass, float(mean_fitness)


def should_promote_validation(
    cand_pass_rate: float,
    cand_mean_fitness: float,
    cand_fake_lifts: int,
    best_pass_rate: float,
    best_mean_fitness: float,
    best_fake_lifts: int,
    n_trials: int = 0,
    fake_penalty_per_lift: float = 0.006,
    max_fake_rate: float = 0.04,
) -> bool:
    """
    Strictly transitive, anti-cheat-capped validation promotion rule without early `fake=0` lock-in.
    - Never promotes if `cand_fake_lifts` exceeds `max(best_fake_lifts, max_allowed_fakes)`
      where `max_allowed_fakes = max(2, int(round(max_fake_rate * n_trials)))` if `n_trials > 0` else `2`.
    - Orders candidates strictly by `(effective_pass_score, -fake_lifts, mean_fitness)`.
    """
    c_fakes = max(0, int(cand_fake_lifts))
    b_fakes = max(0, int(best_fake_lifts))
    max_allowed = max(2, int(round(float(max_fake_rate) * int(n_trials)))) if int(n_trials) > 0 else 2
    if c_fakes > max(b_fakes, max_allowed):
        return False
    c_eff, c_fit = compute_validation_selection_score(
        cand_pass_rate, cand_mean_fitness, c_fakes, fake_penalty_per_lift=fake_penalty_per_lift
    )
    b_eff, b_fit = compute_validation_selection_score(
        best_pass_rate, best_mean_fitness, b_fakes, fake_penalty_per_lift=fake_penalty_per_lift
    )
    if c_eff > b_eff + 1e-6:
        return True
    if abs(c_eff - b_eff) <= 1e-6:
        if c_fakes < b_fakes:
            return True
        if c_fakes == b_fakes and c_fit > b_fit + 1e-4:
            return True
    return False


def _atomic_json_dump(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _save_latest_state(
    path: str,
    brain: PhaseTactileNeuralEngine,
    opt: EggrollOptimizer,
    trainer_state: Dict[str, Any],
    metadata: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    payload = {
        "config": brain.cfg.__dict__,
        "state_dict": {k: v.detach().cpu() for k, v in brain.state_dict().items()},
        "metadata": metadata,
        "optimizer_state_dict": opt.adamw.state_dict(),
        "trainer_state": trainer_state,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _format_skill_str(stats_dict: Dict[str, Any]) -> str:
    per_sk = stats_dict.get("per_skill", {})
    if not per_sk:
        return ""
    parts = []
    for sk in ("pick", "place", "push"):
        if sk in per_sk:
            s = per_sk[sk]
            parts.append(f"{sk}={s['pass_rate']*100:.0f}%({s['mean_fitness']:+.2f})")
    return " | " + " ".join(parts) if parts else ""


def run_training(
    objects: Sequence[str] = ("pen", "sphere_small", "cylinder_slender"),
    generations: int = 70,
    pop_size: int = 24,
    chunk_worlds: int = 8,
    rank: int = 2,
    sigma: float = 0.028,
    sigma_end: float = 0.016,
    lr: float = 5e-4,
    lr_end: float = 0.0,
    weight_decay: float = 1e-2,
    jitter_xy_mm: float = 7.0,
    jitter_yaw_deg: float = 7.0,
    eval_every: int = 10,
    checkpoint_path: str = "checkpoints/eggroll_tactile_engine.pt",
    metrics_out_path: str = "checkpoints/eggroll_tactile_metrics.json",
    hard_cases_dir: str = "evolution/hard_cases",
    seed: int = 42,
    resume_path: str = "",
    skills: Sequence[str] = ("pick",),
    skill_weights: Optional[Sequence[float]] = None,
    max_gpu_slots: int = 0,
    n_groups: int = 0,
    trials_per_object: int = 4,
    place_trials_per_object: int = 2,
    push_trials_per_object: int = 2,
    scenario_cache_dir: str = "",
    latest_checkpoint_path: str = "",
    resume_state: bool = False,
) -> Dict[str, object]:
    if int(pop_size) < 4 or int(pop_size) % 2 != 0:
        raise ValueError(f"pop_size={pop_size} must be an even integer >= 4")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for WarpEvolutionEnv EGGROLL training")

    resolved_objects = _resolve_objects(objects)
    norm_skills = tuple(dict.fromkeys(str(s).strip().lower() for s in skills if str(s).strip())) or ("pick",)
    latest_ckpt = latest_checkpoint_path or _default_latest_path(checkpoint_path)

    device = torch.device("cuda")
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(metrics_out_path)), exist_ok=True)

    loaded_state_payload: Optional[Dict[str, Any]] = None
    if resume_state and latest_ckpt and os.path.isfile(latest_ckpt):
        loaded_state_payload = torch.load(latest_ckpt, map_location=device, weights_only=False)
        cfg = PhaseTactileConfig(**loaded_state_payload["config"])
        brain = PhaseTactileNeuralEngine(cfg).to(device)
        brain.load_state_dict(loaded_state_payload["state_dict"], strict=True)
        brain.eval()
        print(f"[EGGROLL] Resumed full trainer state from {latest_ckpt} ({loaded_state_payload.get('metadata', {})})")
    elif resume_path and os.path.isfile(resume_path):
        brain, prev_meta = PhaseTactileNeuralEngine.load_checkpoint(resume_path, device=device)
        brain.train(False)
        print(f"[EGGROLL] Warm-started weights from {resume_path} ({prev_meta})")
    else:
        cfg = PhaseTactileConfig(eggroll_rank=int(rank))
        brain = PhaseTactileNeuralEngine(cfg).to(device)
        brain.eval()

    print(
        f"[EGGROLL] Initialized PhaseTactileNeuralEngine: {brain.count_parameters():,} params | "
        f"objects={len(resolved_objects)}{list(resolved_objects[:5]) if len(resolved_objects) > 5 else list(resolved_objects)} | "
        f"skills={list(norm_skills)} | P={pop_size} chunk_W={chunk_worlds} | gens={generations}"
    )

    env = WarpEvolutionEnv(
        object_names=resolved_objects,
        chunk_worlds=int(chunk_worlds),
        seed=int(seed),
        device=device,
        skills=norm_skills,
        skill_weights=skill_weights,
        max_gpu_slots=int(max_gpu_slots),
        scenario_cache_dir=scenario_cache_dir or None,
    )
    pool = HardCasePool(root_dir=hard_cases_dir)

    try:
        val_trials = env.build_validation_suite(
            trials_per_object=int(trials_per_object),
            jitter_xy_mm=float(jitter_xy_mm),
            jitter_yaw_deg=float(jitter_yaw_deg),
            seed=int(seed) + 999,
            place_trials_per_object=int(place_trials_per_object),
            push_trials_per_object=int(push_trials_per_object),
        )

        baseline_ol = env.evaluate_suite(None, val_trials, use_brain=False)
        init_val = env.evaluate_suite(brain, val_trials, use_brain=True)

        print(
            f"[Baseline Open-Loop]   pass={baseline_ol['pass_rate']*100:5.1f}% | "
            f"fit={baseline_ol['mean_fitness']:+6.3f} | lift={baseline_ol['mean_lift_cm']:+5.1f}cm | "
            f"fake={baseline_ol['fake_lifts']}{_format_skill_str(baseline_ol)}"
        )
        print(
            f"[Gen-0 Initial Brain]  pass={init_val['pass_rate']*100:5.1f}% | "
            f"fit={init_val['mean_fitness']:+6.3f} | lift={init_val['mean_lift_cm']:+5.1f}cm | "
            f"fake={init_val['fake_lifts']}{_format_skill_str(init_val)}"
        )
        for obj_n, st in baseline_ol["per_object"].items():
            st0 = init_val["per_object"][obj_n]
            print(
                f"   - {obj_n:18s}: OpenLoop pass={st['pass_rate']*100:5.1f}% fit={st['mean_fitness']:+6.3f} | "
                f"Gen0 pass={st0['pass_rate']*100:5.1f}% fit={st0['mean_fitness']:+6.3f}"
            )

        best_pass = float(init_val["pass_rate"])
        best_fit = float(init_val["mean_fitness"])
        best_fakes = int(init_val["fake_lifts"])
        best_val = init_val
        promoted = False
        best_gen = 0
        start_gen = 0
        history: List[Dict[str, object]] = []

        opt = EggrollOptimizer(
            brain,
            lr=float(lr),
            weight_decay=float(weight_decay),
            grad_clip=2.0,
        )

        if loaded_state_payload is not None:
            tr_st = dict(loaded_state_payload.get("trainer_state", {}))
            opt_sd = loaded_state_payload.get("optimizer_state_dict")
            if opt_sd is not None:
                opt.adamw.load_state_dict(opt_sd)
            start_gen = int(tr_st.get("generation", 0))
            best_pass = float(tr_st.get("best_pass", best_pass))
            best_fit = float(tr_st.get("best_fit", best_fit))
            best_fakes = int(tr_st.get("best_fakes", best_fakes))
            best_gen = int(tr_st.get("best_gen", best_gen))
            promoted = bool(tr_st.get("promoted", promoted))
            history = list(tr_st.get("history", []))
            if "best_val" in tr_st:
                best_val = tr_st["best_val"]
            for _ in range(start_gen):
                rng.integers(1, 1000)

        if loaded_state_payload is None and (not resume_path or not os.path.isfile(checkpoint_path)):
            brain.save_checkpoint(
                checkpoint_path,
                metadata={
                    "generation": 0,
                    "val_pass_rate": best_pass,
                    "val_mean_fitness": best_fit,
                    "val_fake_lifts": best_fakes,
                    "baseline_ol_pass_rate": float(baseline_ol["pass_rate"]),
                    "baseline_ol_mean_fitness": float(baseline_ol["mean_fitness"]),
                    "objects": list(resolved_objects),
                    "skills": list(norm_skills),
                },
            )

        K = int(pop_size) // 2
        if int(n_groups) > 0 and K % int(n_groups) == 0:
            resolved_groups = int(n_groups)
        else:
            target_ppc = max(1, int(chunk_worlds) // 2)
            if K >= target_ppc and K % target_ppc == 0 and (K // target_ppc) >= 2:
                resolved_groups = K // target_ppc
            elif len(resolved_objects) > 0 and K % len(resolved_objects) == 0:
                resolved_groups = len(resolved_objects)
            elif K % 2 == 0:
                resolved_groups = 2
            else:
                resolved_groups = 1

        def _build_summary() -> Dict[str, object]:
            return {
                "objects": list(resolved_objects),
                "skills": list(norm_skills),
                "generations": int(generations),
                "pop_size": int(pop_size),
                "chunk_worlds": int(chunk_worlds),
                "n_groups": int(resolved_groups),
                "best_generation": int(best_gen),
                "promoted_over_init": bool(promoted),
                "baseline_open_loop": {k: v for k, v in baseline_ol.items() if k != "trials"},
                "gen0_initial": {k: v for k, v in init_val.items() if k != "trials"},
                "best_evolved": {k: v for k, v in best_val.items() if k != "trials"},
                "history": history,
            }

        for gen in range(start_gen + 1, int(generations) + 1):
            t_g0 = time.perf_counter()
            frac = float(gen - 1) / float(max(1, int(generations) - 1))
            cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
            sigma_now = float(sigma_end) + (float(sigma) - float(sigma_end)) * cos_f
            lr_target = float(lr_end) if float(lr_end) > 0.0 else (0.15 * float(lr))
            lr_now = lr_target + (float(lr) - lr_target) * cos_f
            for pg in opt.adamw.param_groups:
                pg["lr"] = lr_now

            hc_samples = pool.sample_weighted(resolved_groups, rng=rng, object_filter=resolved_objects, skill=None)
            trials = env.sample_training_trials(
                n_groups=resolved_groups,
                rng=rng,
                jitter_xy_mm=float(jitter_xy_mm),
                jitter_yaw_deg=float(jitter_yaw_deg),
                hard_cases=hc_samples,
                hard_frac=0.30,
            )
            pair_seeds = [int(s) for s in rng.integers(1, 2_000_000_000, size=K)]
            pop_res = env.evaluate_population(brain, trials, pair_seeds, sigma=sigma_now)
            opt_stats = opt.step(
                pair_seeds,
                pop_res["fitness_plus"],
                pop_res["fitness_minus"],
                sigma=sigma_now,
                group_ids=pop_res["group_ids"],
            )
            dt_gen = time.perf_counter() - t_g0

            objs_str = ",".join(f"{t.object_name}:{t.skill[0].upper()}" for t in trials)
            print(
                f"Gen {gen:03d}/{generations:03d} | batch=[{objs_str}] | "
                f"fit={pop_res['mean_fitness']:+6.3f} pass={pop_res['pass_rate']*100:5.1f}% "
                f"fake={pop_res['fake_lifts']} | gnorm={opt_stats['grad_norm']:.2f} "
                f"sigma={sigma_now:.4f} lr={lr_now:.1e} | {dt_gen:.2f}s{_format_skill_str(pop_res)}"
            )
            log_event(
                "evolution.train",
                "eggroll_gen",
                f"Gen {gen}/{generations}: fit={pop_res['mean_fitness']:+.3f} pass={pop_res['pass_rate']*100:.1f}% fake={pop_res['fake_lifts']} gnorm={opt_stats['grad_norm']:.2f}",
                level=logging.DEBUG,
                gen=gen,
                objects=[f"{t.object_name}:{t.skill}" for t in trials],
                mean_fitness=_safe_round(pop_res["mean_fitness"]),
                pass_rate=_safe_round(pop_res["pass_rate"]),
                fake_lifts=int(pop_res["fake_lifts"]),
                grad_norm=_safe_round(opt_stats["grad_norm"]),
                per_skill=pop_res.get("per_skill", {}),
                sigma=sigma_now,
                lr=lr_now,
                dt_s=dt_gen,
            )
            if opt_stats.get("skipped_nonfinite"):
                log_anomaly(
                    "evolution.train",
                    "EGGROLL_NONFINITE_STEP",
                    f"Gen {gen} skipped AdamW update due to non-finite grad_norm={opt_stats['grad_norm']}",
                    severity="WARNING",
                    gen=gen,
                )
            if int(pop_res["fake_lifts"]) > 0:
                log_anomaly(
                    "evolution.train",
                    "EGGROLL_FAKE_LIFT_DETECTED",
                    f"Gen {gen} recorded {pop_res['fake_lifts']} fake/1-finger lifts during training rollouts",
                    severity="WARNING",
                    gen=gen,
                    fake_lifts=int(pop_res["fake_lifts"]),
                )
            if (not math.isfinite(float(opt_stats["grad_norm"]))) or float(opt_stats["grad_norm"]) > 5000.0:
                log_anomaly(
                    "evolution.train",
                    "EGGROLL_GRAD_SPIKE",
                    f"Gen {gen} abnormal grad_norm={opt_stats['grad_norm']}",
                    severity="WARNING",
                    gen=gen,
                    grad_norm=_safe_round(opt_stats["grad_norm"]),
                )
            if float(pop_res["pass_rate"]) <= 0.0:
                log_anomaly(
                    "evolution.train",
                    "EGGROLL_ZERO_PASS_GEN",
                    f"Gen {gen} had 0.0% pass rate on {objs_str}",
                    severity="WARNING",
                    gen=gen,
                    objects=objs_str,
                )

            gen_row: Dict[str, object] = {
                "gen": gen,
                "train_fitness": _safe_round(pop_res["mean_fitness"], 4),
                "train_pass_rate": _safe_round(pop_res["pass_rate"], 4),
                "train_fake_lifts": int(pop_res["fake_lifts"]),
                "per_skill_train": pop_res.get("per_skill", {}),
                "sigma": round(sigma_now, 5),
                "lr": round(lr_now, 6),
                "dt_s": round(dt_gen, 3),
            }

            if (gen % max(1, int(eval_every)) == 0) or (gen == int(generations)):
                val_res = env.evaluate_suite(brain, val_trials, use_brain=True)
                for tr in val_res["trials"]:
                    if tr.get("hard_case_id"):
                        pool.record_outcome(str(tr["hard_case_id"]), bool(tr["passed"]))

                fakes_now = int(val_res["fake_lifts"])
                beat_best = should_promote_validation(
                    cand_pass_rate=float(val_res["pass_rate"]),
                    cand_mean_fitness=float(val_res["mean_fitness"]),
                    cand_fake_lifts=fakes_now,
                    best_pass_rate=best_pass,
                    best_mean_fitness=best_fit,
                    best_fake_lifts=best_fakes,
                    n_trials=int(val_res.get("n", len(val_trials))),
                )
                status_tag = "PROMOTED" if beat_best else "kept_best"
                print(
                    f"  [VAL Gen {gen:03d}] pass={val_res['pass_rate']*100:5.1f}% "
                    f"fit={val_res['mean_fitness']:+6.3f} lift={val_res['mean_lift_cm']:+5.1f}cm "
                    f"fake={val_res['fake_lifts']}{_format_skill_str(val_res)} -> {status_tag}"
                )
                log_event(
                    "evolution.train",
                    "eggroll_val",
                    f"Val Gen {gen}: pass={val_res['pass_rate']*100:.1f}% fit={val_res['mean_fitness']:+.3f} lift={val_res['mean_lift_cm']:+.1f}cm fake={val_res['fake_lifts']} ({status_tag})",
                    level=logging.INFO,
                    gen=gen,
                    status=status_tag,
                    val_pass_rate=float(val_res["pass_rate"]),
                    val_mean_fitness=float(val_res["mean_fitness"]),
                    val_fake_lifts=int(val_res["fake_lifts"]),
                    per_skill=val_res.get("per_skill", {}),
                )
                gen_row["val_pass_rate"] = _safe_round(val_res["pass_rate"], 4)
                gen_row["val_mean_fitness"] = _safe_round(val_res["mean_fitness"], 4)
                gen_row["val_fake_lifts"] = int(val_res["fake_lifts"])
                gen_row["val_per_skill"] = val_res.get("per_skill", {})

                if beat_best:
                    best_pass = float(val_res["pass_rate"])
                    best_fit = float(val_res["mean_fitness"])
                    best_fakes = fakes_now
                    best_val = val_res
                    best_gen = gen
                    promoted = True
                    brain.save_checkpoint(
                        checkpoint_path,
                        metadata={
                            "generation": gen,
                            "val_pass_rate": best_pass,
                            "val_mean_fitness": best_fit,
                            "val_fake_lifts": best_fakes,
                            "baseline_ol_pass_rate": float(baseline_ol["pass_rate"]),
                            "baseline_ol_mean_fitness": float(baseline_ol["mean_fitness"]),
                            "objects": list(resolved_objects),
                            "skills": list(norm_skills),
                            "per_skill": val_res.get("per_skill", {}),
                        },
                    )

                history.append(gen_row)
                _atomic_json_dump(metrics_out_path, _build_summary())
                _save_latest_state(
                    latest_ckpt,
                    brain=brain,
                    opt=opt,
                    trainer_state={
                        "generation": gen,
                        "best_pass": best_pass,
                        "best_fit": best_fit,
                        "best_fakes": best_fakes,
                        "best_gen": best_gen,
                        "promoted": promoted,
                        "best_val": {k: v for k, v in best_val.items() if k != "trials"},
                        "history": history,
                    },
                    metadata={
                        "generation": gen,
                        "val_pass_rate": float(val_res["pass_rate"]),
                        "val_mean_fitness": float(val_res["mean_fitness"]),
                        "objects": list(resolved_objects),
                        "skills": list(norm_skills),
                    },
                )
            else:
                history.append(gen_row)

        summary = _build_summary()
        _atomic_json_dump(metrics_out_path, summary)

        print("\n=== EGGROLL Validation Comparison (Held-Out Jitter + Multi-Skill) ===")
        print(
            f"Open-Loop Baseline : pass={baseline_ol['pass_rate']*100:5.1f}% | "
            f"fit={baseline_ol['mean_fitness']:+6.3f} | lift={baseline_ol['mean_lift_cm']:+5.1f}cm | fake={baseline_ol['fake_lifts']}{_format_skill_str(baseline_ol)}"
        )
        print(
            f"Gen-0 Brain        : pass={init_val['pass_rate']*100:5.1f}% | "
            f"fit={init_val['mean_fitness']:+6.3f} | lift={init_val['mean_lift_cm']:+5.1f}cm | fake={init_val['fake_lifts']}{_format_skill_str(init_val)}"
        )
        print(
            f"Best Evolved (g={best_gen:02d}): pass={best_val['pass_rate']*100:5.1f}% | "
            f"fit={best_val['mean_fitness']:+6.3f} | lift={best_val['mean_lift_cm']:+5.1f}cm | fake={best_val['fake_lifts']}{_format_skill_str(best_val)}"
        )
        for obj_n in resolved_objects:
            b_o = baseline_ol["per_object"][obj_n]
            e_o = best_val["per_object"][obj_n]
            print(
                f"  {obj_n:18s}: OpenLoop pass={b_o['pass_rate']*100:5.1f}% fit={b_o['mean_fitness']:+6.3f} -> "
                f"Evolved pass={e_o['pass_rate']*100:5.1f}% fit={e_o['mean_fitness']:+6.3f} (fake={e_o['fake_lifts']})"
            )
        return summary
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="EGGROLL Tactile Reflex GPU Evolution Trainer")
    parser.add_argument("--objects", nargs="+", default=["pen", "sphere_small", "cylinder_slender"])
    parser.add_argument("--skills", nargs="+", default=["pick"])
    parser.add_argument("--skill-weights", nargs="+", type=float, default=None)
    parser.add_argument("--generations", type=int, default=70)
    parser.add_argument("--pop-size", type=int, default=24)
    parser.add_argument("--chunk-worlds", type=int, default=8)
    parser.add_argument("--max-gpu-slots", type=int, default=0)
    parser.add_argument("--n-groups", type=int, default=0)
    parser.add_argument("--trials-per-object", type=int, default=4)
    parser.add_argument("--place-trials-per-object", type=int, default=2)
    parser.add_argument("--push-trials-per-object", type=int, default=2)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--sigma", type=float, default=0.028)
    parser.add_argument("--sigma-end", type=float, default=0.016)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lr-end", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--jitter-xy-mm", type=float, default=7.0)
    parser.add_argument("--jitter-yaw-deg", type=float, default=7.0)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/eggroll_tactile_engine.pt")
    parser.add_argument("--latest-checkpoint", type=str, default="")
    parser.add_argument("--metrics-out", type=str, default="checkpoints/eggroll_tactile_metrics.json")
    parser.add_argument("--hard-cases-dir", type=str, default="evolution/hard_cases")
    parser.add_argument("--scenario-cache-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--resume-state", action="store_true")
    parser.add_argument("--log-level", type=str, default=None, help="Console log level (DEBUG, INFO, WARNING)")
    args = parser.parse_args()

    init_logging(app_name="eggroll_train", console_level=args.log_level)
    log_event(
        "evolution.train",
        "train_eggroll_cli_start",
        f"Starting EGGROLL CLI training (gens={args.generations}, P={args.pop_size}, W={args.chunk_worlds}, objects={args.objects}, skills={args.skills})",
        level=logging.INFO,
        resume=args.resume,
        resume_state=bool(args.resume_state),
        checkpoint=args.checkpoint,
    )
    run_training(
        objects=args.objects,
        generations=args.generations,
        pop_size=args.pop_size,
        chunk_worlds=args.chunk_worlds,
        rank=args.rank,
        sigma=args.sigma,
        sigma_end=args.sigma_end,
        lr=args.lr,
        lr_end=args.lr_end,
        weight_decay=args.weight_decay,
        jitter_xy_mm=args.jitter_xy_mm,
        jitter_yaw_deg=args.jitter_yaw_deg,
        eval_every=args.eval_every,
        checkpoint_path=args.checkpoint,
        metrics_out_path=args.metrics_out,
        hard_cases_dir=args.hard_cases_dir,
        seed=args.seed,
        resume_path=args.resume,
        skills=args.skills,
        skill_weights=args.skill_weights,
        max_gpu_slots=args.max_gpu_slots,
        n_groups=args.n_groups,
        trials_per_object=args.trials_per_object,
        place_trials_per_object=args.place_trials_per_object,
        push_trials_per_object=args.push_trials_per_object,
        scenario_cache_dir=args.scenario_cache_dir,
        latest_checkpoint_path=args.latest_checkpoint,
        resume_state=bool(args.resume_state),
    )


if __name__ == "__main__":
    main()
