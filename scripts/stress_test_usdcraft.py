#!/usr/bin/env python3
"""Full stress test runner across all curated USDCraft v2 objects in PhysicsGraspStudio."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse
import gc
import json
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from assets.usdcraft_importer import load_usdcraft_catalog
from physics_grasp_gui import DEFAULT_USDCRAFT_CATALOG, PhysicsGraspStudio


def _condense_phase_summaries(phase_summaries: object) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    if not isinstance(phase_summaries, (list, tuple)):
        return out
    for ps in phase_summaries:
        if not isinstance(ps, dict):
            continue
        out.append({
            "phase": str(ps.get("phase", "")),
            "ticks": int(ps.get("ticks", 0)),
            "end_lift_cm": round(float(ps.get("end_lift_cm", 0.0)), 2),
            "peak_lift_cm": round(float(ps.get("peak_lift_cm", 0.0)), 2),
            "end_2s": bool(ps.get("end_2s", False)),
            "two_s_frac": round(float(ps.get("two_s_frac", 0.0)), 3),
            "max_target_f": round(float(ps.get("max_target_f", 0.0)), 2),
        })
    return out


def _build_aggregate(records: List[Dict[str, object]], args: argparse.Namespace) -> Dict[str, object]:
    by_type: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for rec in records:
        by_type[str(rec.get("physics_type", "unknown"))].append(rec)

    def _stats(items: List[Dict[str, object]]) -> Dict[str, object]:
        n = len(items)
        if n == 0:
            return {
                "total": 0,
                "crashes": 0,
                "studio_pass": 0,
                "studio_pass_rate_pct": 0.0,
                "strict_2s_pass": 0,
                "strict_2s_pass_rate_pct": 0.0,
                "top_sim_verified": 0,
                "top_sim_verified_rate_pct": 0.0,
                "mean_lift_cm": 0.0,
                "mean_peak_cm": 0.0,
                "mean_max_force_N": 0.0,
                "mean_total_s": 0.0,
            }
        ok_items = [x for x in items if x.get("status") != "CRASH"]
        crashes = sum(1 for x in items if x.get("status") == "CRASH")
        s_pass = sum(1 for x in ok_items if x.get("studio_pass"))
        t_pass = sum(1 for x in ok_items if x.get("strict_2s_pass"))
        sim_v = sum(1 for x in ok_items if x.get("top_sim_verified"))
        denom = max(1, len(ok_items))
        return {
            "total": n,
            "crashes": crashes,
            "studio_pass": s_pass,
            "studio_pass_rate_pct": round(100.0 * s_pass / float(n), 2),
            "strict_2s_pass": t_pass,
            "strict_2s_pass_rate_pct": round(100.0 * t_pass / float(n), 2),
            "top_sim_verified": sim_v,
            "top_sim_verified_rate_pct": round(100.0 * sim_v / float(n), 2),
            "mean_lift_cm": round(sum(float(x.get("lift_cm", 0.0)) for x in ok_items) / denom, 2),
            "mean_peak_cm": round(sum(float(x.get("peak_cm", 0.0)) for x in ok_items) / denom, 2),
            "mean_max_force_N": round(sum(float(x.get("max_f", 0.0)) for x in ok_items) / denom, 2),
            "mean_total_s": round(sum(float(x.get("total_s", 0.0)) for x in items) / max(1, n), 2),
        }

    diag_counts: Counter = Counter()
    fail_assets: List[str] = []
    for rec in records:
        if rec.get("status") == "CRASH" or (not rec.get("studio_pass")):
            fail_assets.append(f"{rec['asset_id']} ({rec['physics_type']}: {rec['category']})")
        for code in rec.get("diag_codes", []):
            diag_counts[str(code)] += 1

    return {
        "config": {
            "catalog": args.catalog,
            "seed": int(args.seed),
            "top_k": int(args.top_k),
            "max_attempts": int(args.max_attempts),
            "use_neural_reflex": bool(not args.no_reflex),
        },
        "overall": _stats(records),
        "by_physics_type": {pt: _stats(by_type[pt]) for pt in sorted(by_type.keys())},
        "diag_code_counts": dict(diag_counts.most_common()),
        "failed_assets": fail_assets,
        "results": records,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stress-test grasp planning & execution on all USDCraft v2 assets.")
    parser.add_argument("--catalog", type=str, default=DEFAULT_USDCRAFT_CATALOG)
    parser.add_argument("--out-json", type=str, default=os.path.join(_REPO_ROOT, "evaluation", "benchmarks", "usdcraft_stress_results.json"))
    parser.add_argument("--out-jsonl", type=str, default=os.path.join(_REPO_ROOT, "evaluation", "benchmarks", "usdcraft_stress_results.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--no-reflex", action="store_true")
    parser.add_argument("--physics-types", type=str, default="")
    args = parser.parse_args(argv)

    entries = load_usdcraft_catalog(args.catalog)
    if args.physics_types.strip():
        keep = {p.strip() for p in args.physics_types.split(",") if p.strip()}
        entries = [e for e in entries if e.physics_type in keep]
    entries = sorted(entries, key=lambda e: (e.physics_type, e.asset_id))

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(args.out_jsonl):
        os.remove(args.out_jsonl)

    records: List[Dict[str, object]] = []
    studio = PhysicsGraspStudio(show_viewer=False)
    studio.auto_log_hard_cases = False
    t_all = time.perf_counter()

    try:
        total = len(entries)
        print(f"Running USDCraft v2 stress test across {total} assets (seed={args.seed}, top_k={args.top_k}, max_attempts={args.max_attempts}, reflex={not args.no_reflex})", flush=True)
        for idx, entry in enumerate(entries, start=1):
            t_start = time.perf_counter()
            rec: Dict[str, object] = {
                "index": idx,
                "asset_id": entry.asset_id,
                "category": entry.category,
                "physics_type": entry.physics_type,
                "catalog_mass_kg": round(float(entry.mass_kg), 4),
                "catalog_friction": round(float(entry.friction_slide), 3),
                "scale_factor": round(float(entry.scale_factor), 4),
                "obb_half": [round(float(v), 4) for v in entry.obb_half],
                "effective_grasp_width_m": round(float(entry.effective_grasp_width_m), 4),
                "best_grasp_part": str(entry.best_grasp_part),
                "joint_count": int(entry.joint_count),
                "flex_count": int(entry.flex_count),
                "is_deformable": bool(entry.is_deformable),
            }
            try:
                t0 = time.perf_counter()
                init_st = studio.spawn_scene(
                    shape_choice=f"usdcraft:{entry.asset_id}",
                    seed=int(args.seed),
                    num_clutter=0,
                )
                spawn_s = time.perf_counter() - t0
                init_pose = init_st.get("pose") if isinstance(init_st.get("pose"), dict) else {}

                t1 = time.perf_counter()
                an = studio.analyze_grasps(
                    topology_filter="auto",
                    verify_in_sim=True,
                    top_k_verify=int(args.top_k),
                    grasp_seed=0,
                    activate_preview=False,
                )
                analyze_s = time.perf_counter() - t1

                plans = an.get("plans") or []
                best = plans[0] if plans else None
                hud = an.get("hud") if isinstance(an.get("hud"), dict) else {}

                t2 = time.perf_counter()
                res = studio.execute_pick(
                    cand_choice="0",
                    also_place=False,
                    record_video=False,
                    record_replay=False,
                    log_hard_case=False,
                    max_attempts=int(args.max_attempts),
                    use_neural_reflex=(not args.no_reflex),
                )
                exec_s = time.perf_counter() - t2

                lift_cm = float(res.get("lift_cm", 0.0))
                peak_cm = float(res.get("peak_cm", 0.0))
                final_two_sided = bool(res.get("final_two_sided", False))
                studio_pass = (lift_cm >= 4.5) and (final_two_sided or lift_cm < 5.0)
                strict_2s_pass = (lift_cm >= 4.5) and final_two_sided

                diag = res.get("diagnostics") if isinstance(res.get("diagnostics"), dict) else {}
                diag_items = diag.get("diagnoses") if isinstance(diag.get("diagnoses"), list) else []
                diag_codes = [str(d.get("code", "")) for d in diag_items if isinstance(d, dict) and d.get("code")]
                diag_details = [
                    {"code": str(d.get("code", "")), "detail": str(d.get("detail", ""))}
                    for d in diag_items
                    if isinstance(d, dict)
                ]
                live_pose = res.get("live_pose") if isinstance(res.get("live_pose"), dict) else {}

                rec.update({
                    "status": "PASS" if studio_pass else "FAIL",
                    "studio_pass": bool(studio_pass),
                    "strict_2s_pass": bool(strict_2s_pass),
                    "spawn_s": round(spawn_s, 3),
                    "analyze_s": round(analyze_s, 3),
                    "exec_s": round(exec_s, 3),
                    "total_s": round(time.perf_counter() - t_start, 3),
                    "actual_mass_kg": round(float(init_st.get("mass_kg", entry.mass_kg)), 4),
                    "actual_mu": round(float(init_st.get("friction_mu", entry.friction_slide)), 3),
                    "nflex": int(studio.sim.model.nflex) if studio.sim is not None else 0,
                    "settled_xyz": [
                        round(float(init_pose.get("x", 0.0)), 4),
                        round(float(init_pose.get("y", 0.0)), 4),
                        round(float(init_pose.get("z", 0.0)), 4),
                    ],
                    "settled_grounded": bool(init_pose.get("grounded", True)),
                    "settled_speed": round(float(init_pose.get("speed", 0.0)), 4),
                    "n_candidates": len(plans),
                    "n_sim_verified": sum(1 for p in plans if getattr(p, "sim_verified", False)),
                    "top_topology": str(getattr(best, "topology", "")) if best is not None else "",
                    "top_style": str(getattr(best, "finger_subset", "")) if best is not None else "",
                    "top_part": str(getattr(best, "part_name", "")) if best is not None else "",
                    "top_sim_verified": bool(getattr(best, "sim_verified", False)) if best is not None else False,
                    "top_plan_success": bool(getattr(best, "success", False)) if best is not None else False,
                    "top_q1": round(float(best.wrench_quality.q1_score), 3) if best is not None else 0.0,
                    "top_grip_scale": round(float(getattr(best, "grip_force_scale", 0.0)), 3) if best is not None else 0.0,
                    "top_wrap_deg": round(float(getattr(best, "wrap_angle_deg", 0.0)), 1) if best is not None else 0.0,
                    "top_opp_deg": round(float(getattr(best, "opposition_angle_deg", 0.0)), 1) if best is not None else 0.0,
                    "top_is_vf": bool(str(getattr(best, "topology", "")).startswith("vf_")) if best is not None else False,
                    "hud_grab_score_pct": round(float(hud.get("grab_score_pct", 0.0)), 1),
                    "hud_opp_deg": round(float(hud.get("opposition_angle_deg", 0.0)), 1),
                    "hud_wrap_deg": round(float(hud.get("wrap_angle_deg", 0.0)), 1),
                    "hud_pen_mm": round(float(hud.get("max_penetration_mm", 0.0)), 2),
                    "hud_min_table_clear_mm": round(float(hud.get("min_table_clear_mm", 0.0)), 2),
                    "hud_vlift_pass": bool(hud.get("virtual_lift_pass", False)),
                    "hud_vlift_reason": str(hud.get("virtual_lift_reason", "")),
                    "peak_cm": round(peak_cm, 2),
                    "lift_cm": round(lift_cm, 2),
                    "final_two_sided": final_two_sided,
                    "final_opp_deg": round(float(res.get("final_opp_deg", 0.0)), 1),
                    "lift_two_sided_frac": round(float(res.get("lift_two_sided_frac", 0.0)), 3),
                    "max_f": round(float(res.get("max_f", 0.0)), 2),
                    "max_target_f": round(float(res.get("max_target_f", 0.0)), 2),
                    "sc": int(res.get("sc", 0)),
                    "sh": int(res.get("sh", 0)),
                    "attempts": int(res.get("attempts", 1)),
                    "replanned": bool(res.get("replanned", False)),
                    "neural_reflex_used": bool(res.get("neural_reflex_used", False)),
                    "final_obj_z": round(float(live_pose.get("z", 0.0)), 4),
                    "diag_codes": diag_codes,
                    "diag_details": diag_details,
                    "phase_summaries": _condense_phase_summaries(diag.get("phase_summaries", res.get("phase_summaries"))),
                })
                print(
                    f"[{idx:02d}/{total}] {entry.asset_id:<12} ({entry.physics_type:<11} | {entry.category:<20}) "
                    f"| {rec['status']:<4} | lift={lift_cm:+5.1f}cm peak={peak_cm:+5.1f}cm "
                    f"| 2S={int(final_two_sided)}({rec['final_opp_deg']:.0f}d) "
                    f"| V={int(rec['top_sim_verified'])}/{rec['n_candidates']} ({rec['top_topology']}) "
                    f"| causes={diag_codes}",
                    flush=True,
                )
            except Exception as exc:
                rec.update({
                    "status": "CRASH",
                    "studio_pass": False,
                    "strict_2s_pass": False,
                    "total_s": round(time.perf_counter() - t_start, 3),
                    "error": repr(exc),
                    "traceback": traceback.format_exc()[-1500:],
                    "diag_codes": ["EXCEPTION_CRASH"],
                })
                print(
                    f"[{idx:02d}/{total}] {entry.asset_id:<12} ({entry.physics_type:<11} | {entry.category:<20}) "
                    f"| CRASH | {repr(exc)}",
                    flush=True,
                )

            records.append(rec)
            with open(args.out_jsonl, "a", encoding="utf-8") as fj:
                fj.write(json.dumps(rec) + "\n")
            if idx % 8 == 0:
                gc.collect()
    finally:
        studio.close()

    summary = _build_aggregate(records, args)
    summary["wall_time_s"] = round(time.perf_counter() - t_all, 2)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    ov = summary["overall"]
    print("\n================ USDCRAFT V2 STRESS TEST SUMMARY ================", flush=True)
    print(
        f"Overall: studio_pass={ov['studio_pass']}/{ov['total']} ({ov['studio_pass_rate_pct']:.1f}%) | "
        f"strict_2s={ov['strict_2s_pass']}/{ov['total']} ({ov['strict_2s_pass_rate_pct']:.1f}%) | "
        f"sim_verified={ov['top_sim_verified']}/{ov['total']} ({ov['top_sim_verified_rate_pct']:.1f}%) | "
        f"crashes={ov['crashes']} | wall={summary['wall_time_s']:.1f}s",
        flush=True,
    )
    print("By physics_type:", flush=True)
    for pt, st in summary["by_physics_type"].items():
        print(
            f"  - {pt:<12}: studio={st['studio_pass']}/{st['total']} ({st['studio_pass_rate_pct']:5.1f}%) | "
            f"strict_2s={st['strict_2s_pass']}/{st['total']} ({st['strict_2s_pass_rate_pct']:5.1f}%) | "
            f"sim_V={st['top_sim_verified']}/{st['total']} | mean_lift={st['mean_lift_cm']:+.1f}cm",
            flush=True,
        )
    print(f"Top diagnosis codes: {summary['diag_code_counts']}", flush=True)
    print(f"Saved JSON -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
