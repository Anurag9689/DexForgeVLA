"""
Hugging Face USDCraft Dataset Manifest Fetcher & Stratified Handheld/Tabletop Downloader.

Pulls metadata manifests from `nvidia/USDCraft-10K` (rigid & articulated) and
`nvidia/USDCraft-Daily-10K` (soft solids, cloth surfaces, cables/rods), filters out
fluids and furniture-scale assets, and downloads only the selected asset directories
locally into `data/usdcraft_raw/`.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_DATASETS: Tuple[str, ...] = ("nvidia/USDCraft-10K", "nvidia/USDCraft-Daily-10K")

_EXCLUDE_WORDS = (
    "bed", "sofa", "couch", "wardrobe", "refrigerator", "freezer", "dishwasher",
    "built-in oven", "cooktop", "range hood", "cabinet", "dining table", "desk",
    "chair", "bathtub", "toilet", "washing machine", "clothes dryer", "bookshelf",
    "fireplace", "piano", "ladder", "shelf", "rack", "security gate", "baby walker",
    "comforter", "bedspread", "bed sheet", "throw blanket", "baby blanket",
    "fleece blanket", "coverlet", "muslin blanket", "sherpa blanket", "blanket",
    "bath sheet", "palazzo", "nightgown", "dress", "suit jacket", "trench coat",
    "fluid", "liquid", "pool", "aquarium", "fountain",
)

_HANDHELD_BOOST_WORDS = (
    "sponge", "hand towel", "gym towel", "dish cloth", "dust cloth", "napkin",
    "washcloth", "rag", "cable", "cord", "rope", "strap", "hose", "lanyard",
    "apple", "banana", "orange", "lemon", "pear", "peach", "cupcake", "bread",
    "mug", "cup", "can", "bottle", "jar", "bowl", "kettle", "teapot", "shaker",
    "scissors", "pliers", "hammer", "wrench", "screwdriver", "stapler", "mouse",
    "flashlight", "brush", "spoon", "fork", "knife", "ladle", "whisk", "peeler",
    "toy", "plush", "stress ball", "cushion", "pillow", "glove", "sock", "slipper",
    "cap", "hat", "box", "case", "padlock", "watch", "glasses", "phone", "remote",
    "squeeze", "eraser", "fidget", "timer", "latch",
)


def _norm_target_type(row: Dict[str, str], repo_id: str) -> Optional[str]:
    text = f"{row.get('category', '')} {row.get('title', '')}".lower()
    mechs = str(row.get("mechanisms", "")).upper()
    ptype = str(row.get("physics_type", "")).lower()

    if any(w in text for w in _EXCLUDE_WORDS):
        return None
    if "FLUID" in mechs or "LIQUID" in mechs:
        return None

    if "Daily" in repo_id or mechs:
        rod_flag = str(row.get("rod", "false")).lower() == "true"
        if (rod_flag or "ROD" in mechs) and any(w in text for w in ("cord", "cable", "rope", "strap", "hose", "lanyard", "leash", "wire")):
            return "flex_rod"
        if "VOLUME" in mechs and ("RIGID" not in mechs or any(w in text for w in ("sponge", "foam", "plush", "pillow", "cushion", "toy", "squeeze", "candy", "eraser"))):
            return "flex_soft"
        if "SURFACE" in mechs:
            # Prefer smaller textiles over full garments/sheets
            if any(w in text for w in ("towel", "cloth", "napkin", "wash", "rag", "bib", "flag", "scarf", "apron", "placemat", "cap", "hat")):
                return "flex_cloth"
            return "flex_cloth"
        if "ROD" in mechs:
            return "flex_rod"
        jcnt = int(float(row.get("joint_count", 0) or 0))
        return "articulated" if jcnt >= 1 else "rigid"

    if ptype == "articulated":
        jcnt = int(float(row.get("joint_count", 0) or 0))
        return "articulated" if jcnt >= 1 else "rigid"
    return "rigid"


def _candidate_priority_score(row: Dict[str, str], target_type: str) -> float:
    text = f"{row.get('category', '')} {row.get('title', '')} {row.get('prompt', '')}".lower()
    score = 0.0
    if any(w in text for w in _HANDHELD_BOOST_WORDS):
        score += 5.0
    # Daily-10K provides explicit size clues in prompt/title sometimes
    if "cm" in text:
        for small_tok in ("5 cm", "6 cm", "7 cm", "8 cm", "9 cm", "10 cm", "12 cm", "15 cm", "18 cm", "20 cm", "25 cm", "30 cm", "6.6 x"):
            if small_tok in text:
                score += 4.0
                break
    jcnt = int(float(row.get("joint_count", 0) or 0))
    if target_type == "articulated" and 1 <= jcnt <= 4:
        score += 2.5
    if target_type == "flex_cloth" and any(w in text for w in ("hand towel", "gym towel", "dust cloth", "napkin", "wash", "scarf")):
        score += 4.0
    if target_type == "flex_soft" and any(w in text for w in ("sponge", "squeeze", "candy", "toy", "cupcake", "eraser", "nipple", "ear plug", "brush")):
        score += 4.0
    return score


def fetch_usdcraft_candidates(
    datasets: Sequence[str] = DEFAULT_DATASETS,
    physics_types: Sequence[str] = ("rigid", "articulated", "flex_soft", "flex_cloth", "flex_rod"),
    count: int = 40,
    seed: int = 42,
    meta_cache_dir: str = "data/usdcraft_meta",
    hf_token: Optional[str] = None,
) -> List[Dict[str, object]]:
    """
    Fetches `manifest.csv` files from the requested Hugging Face USDCraft repositories
    and performs stratified sampling of handheld/tabletop candidates per `physics_type`.
    """
    from huggingface_hub import hf_hub_download

    token = hf_token or os.environ.get("HF_TOKEN") or None
    wanted = list(physics_types)
    buckets: Dict[str, List[Dict[str, object]]] = {pt: [] for pt in wanted}

    for repo_id in datasets:
        repo_short = repo_id.split("/")[-1]
        sub_cache = os.path.join(meta_cache_dir, repo_short)
        os.makedirs(sub_cache, exist_ok=True)
        m_path = hf_hub_download(
            repo_id=repo_id,
            filename="manifest.csv",
            repo_type="dataset",
            local_dir=sub_cache,
            token=token,
        )
        with open(m_path, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                pt = _norm_target_type(row, repo_id)
                if pt is None or pt not in buckets:
                    continue
                path_rel = str(row.get("path") or row.get("file_path") or "").strip().strip("/")
                oid = str(row.get("object_id") or "").strip()
                if not path_rel or not oid:
                    continue
                prio = _candidate_priority_score(row, pt)
                buckets[pt].append(
                    {
                        "repo_id": repo_id,
                        "repo_short": repo_short,
                        "object_id": oid,
                        "path": path_rel,
                        "category": str(row.get("category", "")),
                        "title": str(row.get("title", "")),
                        "prompt": str(row.get("prompt", "")),
                        "target_physics_type": pt,
                        "priority": prio,
                        "raw_row": row,
                    }
                )

    rng = np.random.default_rng(int(seed))
    # Allocate per-type targets (balanced weights weighted heavily toward rigid + soft + cloth + articulated + rod)
    weight_map = {
        "rigid": 0.40,
        "articulated": 0.20,
        "flex_soft": 0.18,
        "flex_cloth": 0.14,
        "flex_rod": 0.08,
    }
    w_sum = sum(weight_map.get(pt, 0.2) for pt in wanted) or 1.0
    selected: List[Dict[str, object]] = []
    used_ids = set()

    # Over-sample 2.2x internally? No: caller requests oversampled count if desired, here pick exact count stratified cleanly
    per_pt_target = {
        pt: max(1, int(round(float(count) * (weight_map.get(pt, 0.2) / w_sum))))
        for pt in wanted
    }

    for pt in wanted:
        pool = buckets[pt]
        if not pool:
            continue
        # Sort by priority descending with seeded tie-break noise so top handheld categories are picked first
        noise = rng.uniform(0.0, 2.5, size=len(pool))
        ranked_idx = np.argsort([-(item["priority"] + float(noise[i])) for i, item in enumerate(pool)])
        taken = 0
        seen_cats: Dict[str, int] = {}
        for idx in ranked_idx:
            cand = pool[int(idx)]
            if cand["object_id"] in used_ids:
                continue
            cat = str(cand["category"])
            # Promote category diversity (max 2 per category unless pool exhausted)
            if seen_cats.get(cat, 0) >= 2 and taken < len(pool) // 2:
                continue
            selected.append(cand)
            used_ids.add(cand["object_id"])
            seen_cats[cat] = seen_cats.get(cat, 0) + 1
            taken += 1
            if taken >= per_pt_target[pt]:
                break

    # Top up if any bucket fell short
    if len(selected) < count:
        leftovers: List[Dict[str, object]] = []
        for pt in wanted:
            for item in buckets[pt]:
                if item["object_id"] not in used_ids:
                    leftovers.append(item)
        leftovers.sort(key=lambda r: -float(r["priority"]))
        for item in leftovers:
            selected.append(item)
            used_ids.add(item["object_id"])
            if len(selected) >= count:
                break

    return selected[: int(count)]


def download_selected_assets(
    candidates: Sequence[Dict[str, object]],
    raw_cache_dir: str = "data/usdcraft_raw",
    hf_token: Optional[str] = None,
) -> List[Dict[str, object]]:
    """
    Downloads USD stages, textures, and `meta.json` for each candidate asset into
    `raw_cache_dir/<repo_short>/`, returning enriched records with `local_asset_dir`.
    """
    from huggingface_hub import snapshot_download

    token = hf_token or os.environ.get("HF_TOKEN") or None
    by_repo: Dict[str, List[Dict[str, object]]] = {}
    for c in candidates:
        by_repo.setdefault(str(c["repo_id"]), []).append(dict(c))

    out_records: List[Dict[str, object]] = []
    for repo_id, items in by_repo.items():
        repo_short = repo_id.split("/")[-1]
        repo_dir = os.path.join(raw_cache_dir, repo_short)
        os.makedirs(repo_dir, exist_ok=True)
        for item in items:
            p_rel = str(item["path"]).strip("/")
            local_asset_dir = os.path.join(repo_dir, p_rel)
            if not (os.path.isdir(local_asset_dir) and any(
                f.endswith(".usdc") for _, _, fs in os.walk(local_asset_dir) for f in fs
            )):
                patterns = [
                    f"{p_rel}/meta.json",
                    f"{p_rel}/*.usdc",
                    f"{p_rel}/*.usd",
                    f"{p_rel}/physx/*.usdc",
                    f"{p_rel}/physx/*.usd",
                    f"{p_rel}/physx/*.json",
                    f"{p_rel}/physx/textures/*color*.png",
                    f"{p_rel}/physx/textures/*albedo*.png",
                    f"{p_rel}/physx/textures/*.png",
                    f"{p_rel}/textures/*.png",
                ]
                snapshot_download(
                    repo_id=repo_id,
                    repo_type="dataset",
                    allow_patterns=patterns,
                    ignore_patterns=["*normal.png", "*roughness.png", "*metallic.png", "*.thumbs/**"],
                    local_dir=repo_dir,
                    token=token,
                )
            item["local_asset_dir"] = local_asset_dir
            out_records.append(item)

    return out_records
