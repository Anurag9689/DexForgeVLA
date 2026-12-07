#!/usr/bin/env python3
"""
Offline Analyzer, Single-Test Inspector & Round-1 vs Round-2 Diff Tool
for DexGraspVLA Stress-Sweep Heavy Logs (`evaluation/stress_logger.py`).

Usage:
  python -m evaluation.analyze_stress_logs --run-dir evaluation/stress_runs/round1
  python -m evaluation.analyze_stress_logs --run-dir evaluation/stress_runs/round1 --out-md report.md
  python -m evaluation.analyze_stress_logs --run-dir evaluation/stress_runs/round1 --inspect box_small__p005__i12
  python -m evaluation.analyze_stress_logs --diff evaluation/stress_runs/round1 evaluation/stress_runs/round2
"""

import argparse
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from evaluation.stress_logger import find_object_shard, open_shard_reader
from evaluation.stress_matrix import OBJECT_SLUG_MAP


def _load_summary_rows(run_dir: str) -> List[Dict[str, Any]]:
    csv_path = os.path.join(run_dir, "summary.csv.gz")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing summary file: {csv_path}")
    rows: List[Dict[str, Any]] = []
    with gzip.open(csv_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["passed_b"] = str(r.get("passed", "0")).strip() in ("1", "True", "true")
            rows.append(r)
    return rows


def _pct(p: int, n: int) -> str:
    if n <= 0:
        return "  0.0% (0/0)"
    return f"{100.0 * p / n:5.1f}% ({p}/{n})"


def _bucket_table(rows: List[Dict[str, Any]], key: str, title: str) -> List[str]:
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        k = str(r.get(key, "") or "<none>")
        counts[k][0] += 1
        if r["passed_b"]:
            counts[k][1] += 1
    lines = [f"### {title}", "| Key | Pass Rate | Passed | Total |", "|---|---:|---:|---:|"]
    for k, (tot, pas) in sorted(counts.items(), key=lambda kv: (kv[1][1] / max(1, kv[1][0]), kv[0])):
        lines.append(f"| `{k}` | {100.0 * pas / max(1, tot):.1f}% | {pas} | {tot} |")
    lines.append("")
    return lines


def generate_report(run_dir: str, out_md: Optional[str] = None) -> str:
    rows = _load_summary_rows(run_dir)
    n_tot = len(rows)
    n_pass = sum(1 for r in rows if r["passed_b"])

    lines: List[str] = [
        f"# Stress Sweep Report — `{os.path.basename(os.path.abspath(run_dir))}`",
        "",
        f"- **Total Tests:** `{n_tot}`",
        f"- **Passed (Strict):** `{n_pass}` (`{100.0 * n_pass / max(1, n_tot):.2f}%`)",
        f"- **Failed:** `{n_tot - n_pass}`",
        "",
    ]

    parity_path = os.path.join(run_dir, "cpu_parity_report.json")
    if os.path.exists(parity_path):
        try:
            with open(parity_path, "r", encoding="utf-8") as f:
                pr = json.load(f)
            lines.extend([
                "### CPU MuJoCo + TactileSafetyShield Parity Spot-Check",
                f"- Verified cases: `{pr.get('num_verified', 0)}` | Verdict agreement: `{100.0 * float(pr.get('verdict_agreement_rate', 0.0)):.1f}%` | Mean lift delta: `{float(pr.get('mean_abs_lift_diff_mm', 0.0)):.2f} mm` | Mean cam-clr delta: `{float(pr.get('mean_abs_cam_diff_mm', 0.0)):.2f} mm`",
                "",
            ])
        except Exception:
            pass

    lines.extend(_bucket_table(rows, "object_slug", "Pass Rate by Object"))
    lines.extend(_bucket_table(rows, "family", "Pass Rate by Interaction Family"))
    pick_rows = [r for r in rows if r.get("family") == "pick"]
    if pick_rows:
        lines.extend(_bucket_table(pick_rows, "exact_mode", "Pass Rate by Finger-Subset Mode (Pick)"))
        lines.extend(_bucket_table(pick_rows, "unused_posture", "Pass Rate by Unused-Finger Posture (Pick)"))
    lines.extend(_bucket_table(rows, "pose_label", "Pass Rate by 3D Pose Regime"))
    lines.extend(_bucket_table(rows, "friction_label", "Pass Rate by Friction Regime"))
    lines.extend(_bucket_table(rows, "mass_label", "Pass Rate by Mass Regime"))
    lines.extend(_bucket_table(rows, "clutter_count", "Pass Rate by Clutter Count"))

    # Top Failure Taxonomy Clusters
    tax: Dict[str, int] = defaultdict(int)
    clusters: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for r in rows:
        if r["passed_b"]:
            continue
        reasons = [t for t in str(r.get("failure_reasons", "")).split("|") if t]
        for t in reasons or [str(r.get("primary_failure", "UNKNOWN"))]:
            tax[t] += 1
        ck = (str(r.get("object_slug", "")), str(r.get("family", "")), str(r.get("primary_failure", "")))
        if len(clusters[ck]) < 4:
            clusters[ck].append(str(r.get("test_id", "")))

    lines.append("### Failure Taxonomy Breakdown")
    if tax:
        lines.append("| Reason | Occurrences |")
        lines.append("|---|---:|")
        for tag, cnt in sorted(tax.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{tag}` | {cnt} |")
    else:
        lines.append("_Zero failures recorded!_")
    lines.append("")

    if clusters:
        # Count full cluster totals separately from sample list
        c_tot: Dict[Tuple[str, str, str], int] = defaultdict(int)
        for r in rows:
            if not r["passed_b"]:
                ck = (str(r.get("object_slug", "")), str(r.get("family", "")), str(r.get("primary_failure", "")))
                c_tot[ck] += 1
        lines.append("### Top 20 Failure Clusters (Actionable for Offline Fixes)")
        lines.append("| Object | Family | Primary Failure | Count | Sample `test_id`s |")
        lines.append("|---|---|---|---:|---|")
        for ck, cnt in sorted(c_tot.items(), key=lambda kv: -kv[1])[:20]:
            s_ids = ", ".join(f"`{t}`" for t in clusters[ck][:3])
            lines.append(f"| `{ck[0]}` | `{ck[1]}` | `{ck[2]}` | {cnt} | {s_ids} |")
        lines.append("")

    report = "\n".join(lines)
    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as f:
            f.write(report + "\n")
    return report


def inspect_test_id(run_dir: str, test_id: str) -> str:
    slug = test_id.split("__")[0]
    shard = find_object_shard(run_dir, slug)
    if shard is None:
        raise FileNotFoundError(f"No shard found for {slug!r} in {run_dir}")
    target_rec: Optional[Dict[str, Any]] = None
    with open_shard_reader(shard) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("test_id") == test_id:
                target_rec = obj
                break
    if target_rec is None:
        raise KeyError(f"test_id {test_id!r} not found in {shard}")

    lines: List[str] = [
        f"=== INSPECT {test_id} ===",
        f"Config: {json.dumps(target_rec.get('config', {}))}",
        f"Initial State: {json.dumps(target_rec.get('initial_state', {}))}",
        f"Verdict: {json.dumps(target_rec.get('verdict', {}))}",
        f"Metrics: {json.dumps(target_rec.get('metrics', {}))}",
    ]
    sel = target_rec.get("selection", {})
    lines.append(
        f"Selection: planning_ms={sel.get('planning_ms')} screened={sel.get('candidates_screened')} "
        f"ik_passed={sel.get('ik_passed')} diag={json.dumps(sel.get('optimizer_diag', {}))}"
    )
    if sel.get("chosen_plan"):
        lines.append(f"Chosen Plan: {json.dumps(sel['chosen_plan'])}")
    for idx_c, c in enumerate(sel.get("top_candidates", [])[:5]):
        lines.append(f"  Cand #{idx_c}: {json.dumps(c)}")

    for att in target_rec.get("execution", []):
        ticks = att.get("ticks", [])
        lines.append(
            f"Attempt {att.get('attempt_idx')}: replanned={att.get('replanned')} "
            f"detected_pose={json.dumps(att.get('detected_live_pose'))} ticks={len(ticks)}"
        )
        # Print phase transitions + any anomalous tick (cam<16mm, arm<10mm, skin>15N, sc>0)
        last_phase = None
        for tk in ticks:
            ph = tk[1]
            anom = (float(tk[9]) < 16.0) or (float(tk[10]) < 10.0) or (float(tk[11]) > 15.0) or (int(tk[14]) > 0)
            if ph != last_phase or anom or tk == ticks[-1]:
                flag = " [ANOM]" if anom else ""
                lines.append(
                    f"    t={tk[0]:3d} {ph:14s} oz={tk[4]:+.4f} rpy=({tk[5]:+5.1f},{tk[6]:+5.1f},{tk[7]:+5.1f}) "
                    f"cam={tk[9]:4.1f}mm arm={tk[10]:4.1f}mm skin={tk[11]:4.1f}N clut={tk[12]:4.1f}mm F={tk[13]:5.1f}N sc={tk[14]}{flag}"
                )
                last_phase = ph
    return "\n".join(lines)


def diff_runs(run1_dir: str, run2_dir: str) -> str:
    r1 = {r["test_id"]: r for r in _load_summary_rows(run1_dir)}
    r2 = {r["test_id"]: r for r in _load_summary_rows(run2_dir)}
    common = sorted(set(r1.keys()) & set(r2.keys()))
    p1 = sum(1 for k in common if r1[k]["passed_b"])
    p2 = sum(1 for k in common if r2[k]["passed_b"])
    fixed = [k for k in common if (not r1[k]["passed_b"]) and r2[k]["passed_b"]]
    regressed = [k for k in common if r1[k]["passed_b"] and (not r2[k]["passed_b"])]
    still_fail = [k for k in common if (not r1[k]["passed_b"]) and (not r2[k]["passed_b"])]

    lines = [
        f"=== DIFF {os.path.basename(os.path.abspath(run1_dir))} -> {os.path.basename(os.path.abspath(run2_dir))} ===",
        f"Common tests: {len(common)} | Run1 Pass: {_pct(p1, len(common))} -> Run2 Pass: {_pct(p2, len(common))}",
        f"Newly Fixed: {len(fixed)} | Regressed: {len(regressed)} | Still Failing: {len(still_fail)}",
    ]
    if regressed:
        lines.append("Regressions (first 15): " + ", ".join(regressed[:15]))
    if fixed:
        lines.append("Sample Fixed (first 15): " + ", ".join(fixed[:15]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DexGraspVLA GPU Stress Sweep Logs")
    parser.add_argument("--run-dir", type=str, default=None, help="Directory of stress sweep output")
    parser.add_argument("--out-md", type=str, default=None, help="Optional Markdown report path")
    parser.add_argument("--inspect", type=str, default=None, help="Inspect full heavy log of a specific test_id")
    parser.add_argument("--diff", nargs=2, metavar=("RUN1", "RUN2"), default=None, help="Compare two stress run directories")
    args = parser.parse_args()

    if args.diff:
        print(diff_runs(args.diff[0], args.diff[1]))
        return
    if not args.run_dir:
        parser.error("--run-dir is required unless --diff is used")
    if args.inspect:
        print(inspect_test_id(args.run_dir, args.inspect))
        return
    print(generate_report(args.run_dir, out_md=args.out_md))


if __name__ == "__main__":
    main()
