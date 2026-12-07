"""
Streaming Heavy Per-Test Logger for the 117,504-Test Stress Sweep.

Uses a background writer thread + bounded queue to record full moment-by-moment
selection diagnostics, top candidates, per-tick 6-DoF/tactile/clearance telemetry
across every phase & regrasp attempt, summary CSV (`summary.csv.gz`), failure
taxonomy digest (`failure_digest.json`), atomic resume checkpoint (`checkpoint.json`),
and optional incremental GCS bucket sync per completed object shard.
"""

import csv
import datetime
import gzip
import json
import os
import queue
import shutil
import subprocess
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from evaluation.stress_matrix import OBJECT_SLUG_MAP, StressCase

try:
    import zstandard as zstd  # type: ignore

    HAS_ZSTD = True
except Exception:
    zstd = None
    HAS_ZSTD = False


TICK_COLUMNS: Tuple[str, ...] = (
    "t",
    "phase",
    "ox",
    "oy",
    "oz",
    "roll",
    "pitch",
    "yaw",
    "spd",
    "cam_mm",
    "arm_mm",
    "skin_N",
    "clut_mm",
    "hand_N",
    "sc",
)

SUMMARY_COLUMNS: Tuple[str, ...] = (
    "test_id",
    "global_idx",
    "object_slug",
    "phys_idx",
    "inter_idx",
    "family",
    "interaction_label",
    "exact_mode",
    "unused_posture",
    "mass_label",
    "mass_kg",
    "friction_label",
    "friction_mu",
    "pose_label",
    "clutter_count",
    "passed",
    "primary_failure",
    "failure_reasons",
    "final_lift_m",
    "pick_peak_lift_m",
    "hold_drop_m",
    "pre_knock_disp_m",
    "place_xy_err_m",
    "push_fwd_disp_m",
    "push_lat_drift_m",
    "max_tilt_deg",
    "min_wrist_cam_clear_mm",
    "min_arm_clear_mm",
    "max_arm_skin_N",
    "max_clutter_disp_mm",
    "danger_sc_count",
    "attempts_used",
    "pose_detect_err_mm",
    "planning_ms",
)


def _atomic_write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def open_shard_reader(shard_path: str):
    """Opens `.jsonl.zst`, `.jsonl.gz`, or `.jsonl` text stream transparently."""
    if shard_path.endswith(".zst"):
        if not HAS_ZSTD:
            raise RuntimeError(f"Cannot read {shard_path}: `zstandard` is not installed.")
        fh = open(shard_path, "rb")
        dctx = zstd.ZstdDecompressor()
        import io

        stream = dctx.stream_reader(fh)
        return io.TextIOWrapper(stream, encoding="utf-8")
    if shard_path.endswith(".gz"):
        return gzip.open(shard_path, "rt", encoding="utf-8")
    return open(shard_path, "r", encoding="utf-8")


def find_object_shard(out_dir: str, object_slug: str) -> Optional[str]:
    shards_dir = os.path.join(out_dir, "shards")
    for ext in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
        p = os.path.join(shards_dir, f"{object_slug}{ext}")
        if os.path.exists(p):
            return p
    return None


def find_chunk_file(chunks_dir: str, slug: str, chunk_idx: int) -> Optional[str]:
    """Finds a compressed intra-object chunk checkpoint file if present."""
    for ext in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
        p = os.path.join(chunks_dir, f"{slug}__c{chunk_idx:02d}{ext}")
        if os.path.exists(p):
            return p
    return None


def write_verified_chunk(
    chunks_dir: str,
    slug: str,
    chunk_idx: int,
    records: Sequence[Dict[str, Any]],
    prefer_zstd: bool = True,
    gcs_uri: Optional[str] = None,
) -> str:
    """Atomically writes one verified intra-object chunk and optionally uploads it to GCS."""
    os.makedirs(chunks_dir, exist_ok=True)
    tmp_base = os.path.join(chunks_dir, f".{slug}__c{chunk_idx:02d}.tmp.{os.getpid()}")
    writer = _CompressedShardWriter(tmp_base, use_zstd=prefer_zstd)
    try:
        for rec in records:
            writer.write_record(rec)
    finally:
        writer.close()

    ext = ".jsonl.zst" if writer.use_zstd else ".jsonl.gz"
    for old_ext in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
        old_p = os.path.join(chunks_dir, f"{slug}__c{chunk_idx:02d}{old_ext}")
        if old_ext != ext and os.path.exists(old_p):
            os.remove(old_p)
    final_path = os.path.join(chunks_dir, f"{slug}__c{chunk_idx:02d}{ext}")
    os.replace(writer.path, final_path)
    if gcs_uri:
        _upload_file_to_gcs(gcs_uri, final_path, f"chunks/{os.path.basename(final_path)}")
    return final_path


def load_verified_chunk(
    chunks_dir: str,
    slug: str,
    chunk_idx: int,
    expected_ids: Sequence[str],
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Reads and integrity-verifies an intra-object chunk against `expected_ids`."""
    path = find_chunk_file(chunks_dir, slug, chunk_idx)
    if not path or not os.path.exists(path):
        return None
    expected_set = set(expected_ids)
    recs: Dict[str, Dict[str, Any]] = {}
    try:
        with open_shard_reader(path) as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                tid = obj.get("test_id")
                if tid in expected_set:
                    recs[tid] = obj
    except Exception:
        return None
    if len(recs) != len(expected_set) or set(recs.keys()) != expected_set:
        return None
    return recs


def _upload_file_to_gcs(
    gcs_uri: Optional[str],
    local_path: str,
    rel_subpath: str,
    warnings_out: Optional[List[str]] = None,
) -> None:
    if not gcs_uri or not os.path.exists(local_path):
        return
    dst = f"{gcs_uri.rstrip('/')}/{rel_subpath.lstrip('/')}"
    try:
        subprocess.run(
            ["gcloud", "storage", "cp", local_path, dst],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
            timeout=180,
            text=True,
        )
    except Exception as exc:
        if warnings_out is not None:
            warnings_out.append(f"GCS upload failed for {rel_subpath}: {exc}")


class _CompressedShardWriter:
    def __init__(self, path_base: str, use_zstd: bool):
        self.use_zstd = bool(use_zstd and HAS_ZSTD)
        if self.use_zstd:
            self.path = f"{path_base}.jsonl.zst"
            self._raw_fh = open(self.path, "wb")
            cctx = zstd.ZstdCompressor(level=6)
            self._compressor = cctx.stream_writer(self._raw_fh, closefd=False)
            import io

            self._text_fh = io.TextIOWrapper(self._compressor, encoding="utf-8")
        else:
            self.path = f"{path_base}.jsonl.gz"
            self._raw_fh = None
            self._compressor = None
            self._text_fh = gzip.open(self.path, "wt", encoding="utf-8", compresslevel=5)

    def write_record(self, obj: Dict[str, Any]) -> None:
        line = json.dumps(obj, separators=(",", ":"), allow_nan=False)
        self._text_fh.write(line + "\n")

    def flush(self) -> None:
        self._text_fh.flush()

    def close(self) -> None:
        self._text_fh.flush()
        self._text_fh.close()
        if self._compressor is not None:
            try:
                self._compressor.close()
            except Exception:
                pass
        if self._raw_fh is not None:
            self._raw_fh.close()


class StressLogger:
    """Thread-safe streaming logger for heavy stress-test artifacts + GCS sync."""

    def __init__(
        self,
        out_dir: str,
        gcs_uri: Optional[str] = None,
        resume: bool = False,
        prefer_zstd: bool = True,
        shard_only_gcs: bool = False,
    ):
        self.out_dir = os.path.abspath(out_dir)
        self.shards_dir = os.path.join(self.out_dir, "shards")
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.shards_dir, exist_ok=True)

        self.gcs_uri = gcs_uri.rstrip("/") if gcs_uri else None
        self.prefer_zstd = bool(prefer_zstd and HAS_ZSTD)
        self.shard_only_gcs = bool(shard_only_gcs)
        self.checkpoint_path = os.path.join(self.out_dir, "checkpoint.json")
        self.summary_path = os.path.join(self.out_dir, "summary.csv.gz")
        self.digest_path = os.path.join(self.out_dir, "failure_digest.json")

        self.completed_objects: List[str] = []
        self._shard_files: Dict[str, str] = {}
        self._summary_rows: Dict[str, List[Any]] = {}
        self._digest: Dict[str, Any] = self._empty_digest()
        self._gcs_warnings: List[str] = []

        if resume and os.path.exists(self.checkpoint_path):
            self._load_existing_state()
        else:
            # Fresh summary file header
            with gzip.open(self.summary_path, "wt", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(SUMMARY_COLUMNS)

        self._cur_slug: Optional[str] = None
        self._cur_writer: Optional[_CompressedShardWriter] = None
        self._queue: "queue.Queue[Optional[Tuple[str, Any]]]" = queue.Queue(maxsize=4096)
        self._err: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._worker_loop, name="StressLogWriter", daemon=True)
        self._thread.start()

    @staticmethod
    def _empty_digest() -> Dict[str, Any]:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "pass_rate": 0.0,
            "by_object": {},
            "by_family": {},
            "by_mode": {},
            "by_posture": {},
            "by_mass": {},
            "by_friction": {},
            "by_pose": {},
            "by_clutter": {},
            "taxonomy": {},
            "clusters": {},
            "borderline_passes": [],
        }

    def _load_existing_state(self) -> None:
        try:
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                cp = json.load(f)
            self.completed_objects = list(cp.get("completed_objects", []))
            self._shard_files = dict(cp.get("shard_files", {}))
        except Exception:
            self.completed_objects = []
            self._shard_files = {}

        # Reload existing summary rows belonging ONLY to completed objects (discard interrupted shards)
        completed_set = set(self.completed_objects)
        if os.path.exists(self.summary_path):
            try:
                with gzip.open(self.summary_path, "rt", encoding="utf-8", newline="") as f:
                    reader = csv.reader(f)
                    hdr = next(reader, None)
                    if hdr and len(hdr) == len(SUMMARY_COLUMNS):
                        for row in reader:
                            if row and row[2] in completed_set:
                                self._summary_rows[row[0]] = row
            except Exception:
                self._summary_rows.clear()
        self._rebuild_digest_from_summary()
        self._rewrite_summary_csv()

    def _rewrite_summary_csv(self) -> None:
        tmp = f"{self.summary_path}.tmp.{os.getpid()}"
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(SUMMARY_COLUMNS)
            for row in self._summary_rows.values():
                writer.writerow(row)
        os.replace(tmp, self.summary_path)

    @staticmethod
    def _bump_bucket(mapping: Dict[str, Dict[str, Any]], key: str, passed: bool) -> None:
        b = mapping.setdefault(str(key), {"total": 0, "passed": 0, "failed": 0})
        b["total"] += 1
        if passed:
            b["passed"] += 1
        else:
            b["failed"] += 1

    @classmethod
    def _record_row_into_digest(cls, digest: Dict[str, Any], row: Sequence[Any]) -> None:
        # Indices follow SUMMARY_COLUMNS
        test_id = str(row[0])
        obj_slug = str(row[2])
        family = str(row[5])
        exact_mode = str(row[7])
        unused_posture = str(row[8])
        mass_lbl = str(row[9])
        fric_lbl = str(row[11])
        pose_lbl = str(row[13])
        clut_n = str(row[14])
        passed = str(row[15]).lower() in ("1", "true", "yes")
        primary_fail = str(row[16])
        reasons_str = str(row[17])
        final_lift_m = float(row[18]) if row[18] not in ("", "None") else 0.0
        cam_mm = float(row[26]) if row[26] not in ("", "None") else 0.0

        d = digest
        d["total"] += 1
        if passed:
            d["passed"] += 1
        else:
            d["failed"] += 1
        d["pass_rate"] = round(d["passed"] / max(1, d["total"]), 6)

        cls._bump_bucket(d["by_object"], obj_slug, passed)
        cls._bump_bucket(d["by_family"], family, passed)
        if exact_mode:
            cls._bump_bucket(d["by_mode"], exact_mode, passed)
        cls._bump_bucket(d["by_posture"], unused_posture, passed)
        cls._bump_bucket(d["by_mass"], mass_lbl, passed)
        cls._bump_bucket(d["by_friction"], fric_lbl, passed)
        cls._bump_bucket(d["by_pose"], pose_lbl, passed)
        cls._bump_bucket(d["by_clutter"], clut_n, passed)

        if not passed:
            tags = [t for t in reasons_str.split("|") if t] or [primary_fail]
            for tag in tags:
                tb = d["taxonomy"].setdefault(tag, {"count": 0, "sample_test_ids": []})
                tb["count"] += 1
                if len(tb["sample_test_ids"]) < 10 and test_id not in tb["sample_test_ids"]:
                    tb["sample_test_ids"].append(test_id)
            ckey = f"{obj_slug}::{family}::{primary_fail}"
            cb = d["clusters"].setdefault(
                ckey, {"count": 0, "object": obj_slug, "family": family, "tag": primary_fail, "sample_test_ids": []}
            )
            cb["count"] += 1
            if len(cb["sample_test_ids"]) < 5:
                cb["sample_test_ids"].append(test_id)
        else:
            if len(d["borderline_passes"]) < 40 and (
                (family == "pick" and 0.080 <= final_lift_m <= 0.095) or (cam_mm <= 18.0)
            ):
                d["borderline_passes"].append(test_id)

    def _record_summary_in_digest(self, row: Sequence[Any]) -> None:
        self._record_row_into_digest(self._digest, row)

    def _rebuild_digest_from_summary(self) -> None:
        self._digest = self._empty_digest()
        for row in self._summary_rows.values():
            self._record_summary_in_digest(row)

    @staticmethod
    def _build_summary_row(case: StressCase, rec: Dict[str, Any]) -> List[Any]:
        cfg = rec.get("config", {})
        m = rec.get("metrics", {})
        v = rec.get("verdict", {})
        sel = rec.get("selection", {})
        reasons = v.get("reasons", [])
        return [
            case.test_id,
            case.global_idx,
            case.object_slug,
            case.phys_idx,
            case.inter_idx,
            case.family,
            case.interaction.label,
            case.interaction.exact_mode_id or "",
            case.interaction.unused_posture,
            case.mass_label,
            round(float(cfg.get("mass_kg", 0.0)), 4),
            case.friction_label,
            round(float(case.friction_mu), 3),
            case.pose_label,
            case.clutter_count,
            1 if v.get("passed", False) else 0,
            v.get("primary_failure", "UNKNOWN"),
            "|".join(reasons),
            round(float(m.get("final_lift_m", 0.0)), 5),
            round(float(m.get("pick_peak_lift_m", 0.0)), 5),
            round(float(m.get("hold_drop_m", 0.0)), 5),
            round(float(m.get("pre_knock_disp_m", 0.0)), 5),
            round(float(m.get("place_xy_err_m", 0.0)), 5),
            round(float(m.get("push_fwd_disp_m", 0.0)), 5),
            round(float(m.get("push_lat_drift_m", 0.0)), 5),
            round(float(m.get("max_tilt_deg", 0.0)), 2),
            round(float(m.get("min_wrist_cam_clear_m", 0.0)) * 1000.0, 2),
            round(float(m.get("min_arm_clear_m", 0.0)) * 1000.0, 2),
            round(float(m.get("max_arm_skin_N", 0.0)), 2),
            round(float(m.get("max_clutter_disp_m", 0.0)) * 1000.0, 2),
            int(m.get("danger_sc_count", 0)),
            int(m.get("attempts_used", 1)),
            round(float(m.get("pose_detect_err_m", 0.0)) * 1000.0, 2),
            round(float(sel.get("planning_ms", 0.0)), 2),
        ]

    def _gcs_upload_file(self, local_path: str, rel_subpath: str) -> None:
        _upload_file_to_gcs(self.gcs_uri, local_path, rel_subpath, warnings_out=self._gcs_warnings)

    def _worker_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                kind, payload = item
                if kind == "START_OBJECT":
                    slug = str(payload)
                    if self._cur_writer is not None:
                        self._cur_writer.close()
                        self._cur_writer = None
                    path_base = os.path.join(self.shards_dir, slug)
                    # Clean stale leftover incomplete files for this slug
                    for ext in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
                        p = path_base + ext
                        if os.path.exists(p):
                            os.remove(p)
                    self._cur_slug = slug
                    self._cur_writer = _CompressedShardWriter(path_base, use_zstd=self.prefer_zstd)

                elif kind == "RECORD":
                    case, rec = payload
                    if self._cur_writer is None:
                        raise RuntimeError("RECORD queued before START_OBJECT")
                    self._cur_writer.write_record(rec)
                    row = self._build_summary_row(case, rec)
                    self._summary_rows[case.test_id] = row
                    self._record_summary_in_digest(row)

                elif kind == "FINISH_OBJECT":
                    slug = str(payload)
                    shard_path = None
                    if self._cur_writer is not None:
                        shard_path = self._cur_writer.path
                        self._cur_writer.close()
                        self._cur_writer = None
                    if slug not in self.completed_objects:
                        self.completed_objects.append(slug)
                    if shard_path:
                        self._shard_files[slug] = os.path.relpath(shard_path, self.out_dir)
                    self._rewrite_summary_csv()
                    _atomic_write_json(self.digest_path, self._digest)
                    _atomic_write_json(
                        self.checkpoint_path,
                        {
                            "completed_objects": list(self.completed_objects),
                            "shard_files": dict(self._shard_files),
                            "total_completed_tests": len(self._summary_rows),
                            "updated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
                        },
                    )
                    if shard_path:
                        self._gcs_upload_file(shard_path, os.path.relpath(shard_path, self.out_dir))
                    if not self.shard_only_gcs:
                        self._gcs_upload_file(self.checkpoint_path, "checkpoint.json")
                        self._gcs_upload_file(self.digest_path, "failure_digest.json")
                        self._gcs_upload_file(self.summary_path, "summary.csv.gz")

                self._queue.task_done()
        except BaseException as exc:
            self._err = exc
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break

    def _check_err(self) -> None:
        if self._err is not None:
            raise RuntimeError(f"StressLogger background error: {self._err}") from self._err

    def start_object(self, object_slug: str) -> None:
        self._check_err()
        self._queue.put(("START_OBJECT", object_slug))

    def log_test(self, case: StressCase, record: Dict[str, Any]) -> None:
        self._check_err()
        self._queue.put(("RECORD", (case, record)))

    def finish_object(self, object_slug: str) -> None:
        self._check_err()
        self._queue.put(("FINISH_OBJECT", object_slug))
        self._queue.join()
        self._check_err()

    def close(self) -> Dict[str, Any]:
        if self._thread.is_alive():
            self._queue.put(None)
            self._queue.join()
            self._thread.join(timeout=10.0)
        if self._cur_writer is not None:
            self._cur_writer.close()
            self._cur_writer = None
        if self._gcs_warnings:
            print(f"[StressLogger] GCS upload warnings ({len(self._gcs_warnings)}): {self._gcs_warnings[0]}")
        return dict(self._digest)


def merge_worker_runs(
    out_dir: str,
    worker_dirs: Sequence[str],
    gcs_uri: Optional[str] = None,
    cleanup_workers: bool = False,
) -> Dict[str, Any]:
    """
    Merges completed object shards and summary rows from parallel worker directories
    into `out_dir`, writes canonical `summary.csv.gz`, `failure_digest.json`, and
    `checkpoint.json`, optionally syncs merged metadata to GCS, and cleans worker dirs.
    """
    out_abs = os.path.abspath(out_dir)
    shards_dir = os.path.join(out_abs, "shards")
    os.makedirs(shards_dir, exist_ok=True)

    completed_set = set()
    merged_shards: Dict[str, str] = {}
    rows_by_id: Dict[str, List[Any]] = {}

    # Preserve any previously completed objects in out_dir
    cp_main = os.path.join(out_abs, "checkpoint.json")
    if os.path.exists(cp_main):
        try:
            with open(cp_main, "r", encoding="utf-8") as f:
                cp = json.load(f)
            for slug in cp.get("completed_objects", []):
                sp = find_object_shard(out_abs, slug)
                if sp and os.path.exists(sp):
                    completed_set.add(slug)
                    merged_shards[slug] = os.path.relpath(sp, out_abs)
        except Exception:
            pass

    sum_main = os.path.join(out_abs, "summary.csv.gz")
    if os.path.exists(sum_main) and completed_set:
        try:
            with gzip.open(sum_main, "rt", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                hdr = next(reader, None)
                if hdr and len(hdr) == len(SUMMARY_COLUMNS):
                    for row in reader:
                        if row and row[2] in completed_set:
                            rows_by_id[row[0]] = row
        except Exception:
            rows_by_id.clear()

    # Merge completed shards & rows from every worker dir
    for wdir in worker_dirs:
        if not wdir or not os.path.isdir(wdir):
            continue
        w_cp_path = os.path.join(wdir, "checkpoint.json")
        if not os.path.exists(w_cp_path):
            continue
        try:
            with open(w_cp_path, "r", encoding="utf-8") as f:
                w_cp = json.load(f)
            w_completed = set(w_cp.get("completed_objects", []))
        except Exception:
            w_completed = set()
        if not w_completed:
            continue

        valid_w_slugs = set()
        for slug in w_completed:
            src_shard = find_object_shard(wdir, slug)
            if not src_shard or not os.path.exists(src_shard):
                continue
            ext = ".jsonl.zst" if src_shard.endswith(".zst") else (".jsonl.gz" if src_shard.endswith(".gz") else ".jsonl")
            for old_ext in (".jsonl.zst", ".jsonl.gz", ".jsonl"):
                old_p = os.path.join(shards_dir, f"{slug}{old_ext}")
                if os.path.exists(old_p):
                    os.remove(old_p)
            dst_shard = os.path.join(shards_dir, f"{slug}{ext}")
            tmp_dst = f"{dst_shard}.tmp.{os.getpid()}"
            shutil.copy2(src_shard, tmp_dst)
            os.replace(tmp_dst, dst_shard)
            completed_set.add(slug)
            valid_w_slugs.add(slug)
            merged_shards[slug] = os.path.relpath(dst_shard, out_abs)

        w_sum_path = os.path.join(wdir, "summary.csv.gz")
        if os.path.exists(w_sum_path) and valid_w_slugs:
            with gzip.open(w_sum_path, "rt", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                hdr = next(reader, None)
                if hdr and len(hdr) == len(SUMMARY_COLUMNS):
                    for row in reader:
                        if row and row[2] in valid_w_slugs:
                            rows_by_id[row[0]] = row

    sorted_rows = sorted(rows_by_id.values(), key=lambda r: int(r[1]))
    sum_tmp = f"{sum_main}.tmp.{os.getpid()}"
    with gzip.open(sum_tmp, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_COLUMNS)
        for row in sorted_rows:
            writer.writerow(row)
    os.replace(sum_tmp, sum_main)

    digest = StressLogger._empty_digest()
    for row in sorted_rows:
        StressLogger._record_row_into_digest(digest, row)

    digest_path = os.path.join(out_abs, "failure_digest.json")
    _atomic_write_json(digest_path, digest)

    canonical_slugs = list(OBJECT_SLUG_MAP.values())
    ordered_completed = [s for s in canonical_slugs if s in completed_set] + sorted(completed_set - set(canonical_slugs))
    _atomic_write_json(
        cp_main,
        {
            "completed_objects": ordered_completed,
            "shard_files": {s: merged_shards[s] for s in ordered_completed if s in merged_shards},
            "total_completed_tests": len(sorted_rows),
            "updated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        },
    )

    if gcs_uri:
        warnings: List[str] = []
        _upload_file_to_gcs(gcs_uri, cp_main, "checkpoint.json", warnings_out=warnings)
        _upload_file_to_gcs(gcs_uri, digest_path, "failure_digest.json", warnings_out=warnings)
        _upload_file_to_gcs(gcs_uri, sum_main, "summary.csv.gz", warnings_out=warnings)
        if warnings:
            print(f"[StressLogger] Merged GCS upload warnings ({len(warnings)}): {warnings[0]}")

    if cleanup_workers:
        for wdir in worker_dirs:
            if wdir and os.path.isdir(wdir):
                shutil.rmtree(wdir, ignore_errors=True)
        workers_root = os.path.join(out_abs, "_workers")
        if os.path.isdir(workers_root):
            try:
                if not os.listdir(workers_root):
                    os.rmdir(workers_root)
            except OSError:
                pass

    return digest
