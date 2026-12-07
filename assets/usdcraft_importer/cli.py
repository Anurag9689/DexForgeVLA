"""
CLI Runner to Fetch, Gate, Convert, and Validate USDCraft v1/v2 Assets into MuJoCo.

Examples:
  python -m assets.usdcraft_importer.cli --count 40 --out_dir assets/usdcraft_mujoco
  python -m assets.usdcraft_importer.cli --local_dir data/usdcraft_probe --out_dir assets/usdcraft_mujoco
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional, Sequence

from assets.usdcraft_importer.hf_fetcher import (
    DEFAULT_DATASETS,
    download_selected_assets,
    fetch_usdcraft_candidates,
)
from assets.usdcraft_importer.mjcf_builder import (
    CatalogEntry,
    load_usdcraft_catalog,
    save_usdcraft_catalog,
)
from assets.usdcraft_importer.validator import convert_usd_or_urdf_to_mjcf


def _discover_local_asset_dirs(local_dir: str) -> List[Dict[str, object]]:
    found: List[Dict[str, object]] = []
    seen = set()
    for root_d, _, files in os.walk(local_dir):
        if any(f.endswith((".usdc", ".usd", ".urdf", ".obj")) for f in files):
            # Walk up one level if inside physx/ subdir with parent meta.json
            cand_dir = root_d
            if os.path.basename(root_d) == "physx" and os.path.isfile(os.path.join(os.path.dirname(root_d), "meta.json")):
                cand_dir = os.path.dirname(root_d)
            if cand_dir in seen:
                continue
            seen.add(cand_dir)
            meta = {}
            mp = os.path.join(cand_dir, "meta.json")
            if os.path.isfile(mp):
                with open(mp, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            found.append(
                {
                    "repo_id": "local",
                    "object_id": str(meta.get("object_id") or os.path.basename(cand_dir)),
                    "category": str(meta.get("category", "")),
                    "title": str(meta.get("title", "")),
                    "prompt": str(meta.get("prompt", "")),
                    "local_asset_dir": cand_dir,
                    "meta_override": meta,
                }
            )
    return found


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Convert NVIDIA USDCraft v1/v2 Assets into MuJoCo MJCF + <flexcomp>")
    parser.add_argument("--datasets", type=str, nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--local_dir", type=str, default=None, help="Convert already-downloaded local USDC/URDF directories")
    parser.add_argument("--count", type=int, default=40, help="Target number of verified catalog entries to produce")
    parser.add_argument(
        "--physics_types",
        type=str,
        nargs="+",
        default=["rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod"],
    )
    parser.add_argument("--raw_dir", type=str, default="data/usdcraft_raw")
    parser.add_argument("--out_dir", type=str, default="assets/usdcraft_mujoco")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_thumbs", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", default=True)
    args = parser.parse_args(argv)

    catalog_path = os.path.join(args.out_dir, "catalog.json")
    existing = {e.asset_id: e for e in load_usdcraft_catalog(catalog_path)} if args.skip_existing else {}
    records_by_id: Dict[str, CatalogEntry] = dict(existing)

    if args.local_dir:
        candidates = _discover_local_asset_dirs(args.local_dir)
    else:
        # Request 2x candidates to account for Shadow Hand size-gate rejections
        fetch_n = max(int(args.count) * 2, int(args.count) + 12)
        picks = fetch_usdcraft_candidates(
            datasets=args.datasets,
            physics_types=args.physics_types,
            count=fetch_n,
            seed=args.seed,
        )
        candidates = download_selected_assets(picks, raw_cache_dir=args.raw_dir)

    stats = {"ok": 0, "gate_rej": 0, "sim_rej": 0, "err": 0, "skipped": 0}
    target_total = len(records_by_id) + int(args.count) if args.local_dir else int(args.count)

    for rec in candidates:
        if (not args.local_dir) and len(records_by_id) >= target_total:
            break
        raw_oid = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(rec["object_id"])).strip("_")
        if args.skip_existing and raw_oid in records_by_id:
            stats["skipped"] += 1
            continue

        meta_ovr: Dict[str, object] = {}
        if rec.get("target_physics_type"):
            meta_ovr["force_physics_type"] = str(rec["target_physics_type"])
        for k in ("category", "title", "prompt"):
            if rec.get(k):
                meta_ovr[k] = rec[k]

        try:
            entry, g_rep, v_res = convert_usd_or_urdf_to_mjcf(
                str(rec["local_asset_dir"]),
                out_root=args.out_dir,
                meta_override=meta_ovr,
                source_repo=str(rec.get("repo_id", "local")),
                render_thumb=not args.no_thumbs,
            )
            if entry is not None:
                records_by_id[entry.asset_id] = entry
                stats["ok"] += 1
                print(
                    f"[USDCraft->MJCF] OK   [{len(records_by_id):3d}] {entry.asset_id:16s} | "
                    f"{entry.physics_type:11s} | w={entry.effective_grasp_width_m*1000:4.1f}mm "
                    f"m={entry.mass_kg:.3f}kg s={entry.scale_factor:.2f} | {entry.category}"
                )
            elif not g_rep.passed:
                stats["gate_rej"] += 1
                print(f"[USDCraft->MJCF] GATE {raw_oid:16s} | {g_rep.reason}")
            else:
                stats["sim_rej"] += 1
                print(f"[USDCraft->MJCF] SIM  {raw_oid:16s} | {v_res.reason if v_res else 'UNKNOWN'}")
        except Exception as exc:
            stats["err"] += 1
            print(f"[USDCraft->MJCF] ERR  {raw_oid:16s} | {type(exc).__name__}: {str(exc)[:140]}")

    out_list = list(records_by_id.values())
    save_usdcraft_catalog(out_list, catalog_path)
    by_type: Dict[str, int] = {}
    for e in out_list:
        by_type[e.physics_type] = by_type.get(e.physics_type, 0) + 1
    print(f"\n[USDCraft->MJCF] Catalog saved ({len(out_list)} assets) -> {catalog_path}")
    print(f"  Breakdown: {by_type} | stats: {stats}")


if __name__ == "__main__":
    main()
