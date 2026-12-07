"""
Hard-Case Logger & Weighted Replay Sampler for Self-Improving EGGROLL Training.

Persists compact JSON scene snapshots (~1-2 KB each) into `evolution/hard_cases/`
whenever a rollout slips, drops, or triggers a 1-finger cheat warning.
"""

from dataclasses import asdict, dataclass
import json
import os
import time
from typing import List, Optional, Sequence
import uuid

import numpy as np

from diagnostics.verbose_logger import log_exception


@dataclass
class HardCaseRecord:
    """Compact reproducible failure snapshot for targeted evolution curriculum."""

    case_id: str
    timestamp: float
    object_name: str
    skill: str
    seed: int
    obj_pos_3d: List[float]
    obj_quat_wxyz: List[float]
    mass: float
    friction_3d: List[float]
    failure_reason: str
    aim_jitter_xy_m: List[float]
    aim_jitter_yaw_deg: float
    weight: float = 1.0
    solve_streak: int = 0
    notes: str = ""

    @classmethod
    def create(
        cls,
        object_name: str,
        skill: str = "pick",
        seed: int = 42,
        obj_pos_3d: Sequence[float] = (0.24, 0.0, 0.03),
        obj_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mass: float = 0.03,
        friction_3d: Sequence[float] = (0.9, 0.005, 0.0003),
        failure_reason: str = "slip",
        aim_jitter_xy_m: Sequence[float] = (0.0, 0.0),
        aim_jitter_yaw_deg: float = 0.0,
        weight: float = 1.5,
        notes: str = "",
    ) -> "HardCaseRecord":
        ts = time.time()
        uid = uuid.uuid4().hex[:8]
        cid = f"{object_name}_{skill}_{int(ts)}_{uid}"
        return cls(
            case_id=cid,
            timestamp=float(ts),
            object_name=str(object_name),
            skill=str(skill),
            seed=int(seed),
            obj_pos_3d=[float(x) for x in obj_pos_3d[:3]],
            obj_quat_wxyz=[float(q) for q in obj_quat_wxyz[:4]],
            mass=float(mass),
            friction_3d=[float(f) for f in friction_3d[:3]],
            failure_reason=str(failure_reason),
            aim_jitter_xy_m=[float(v) for v in aim_jitter_xy_m[:2]],
            aim_jitter_yaw_deg=float(aim_jitter_yaw_deg),
            weight=float(weight),
            solve_streak=0,
            notes=str(notes),
        )


class HardCasePool:
    """Manages on-disk `evolution/hard_cases/` records and priority-weighted sampling."""

    def __init__(self, root_dir: str = "evolution/hard_cases", max_cases: int = 500):
        self.root_dir = str(root_dir)
        self.max_cases = max(10, int(max_cases))

    def _case_path(self, case_id: str) -> str:
        safe_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in case_id)
        return os.path.join(self.root_dir, f"{safe_id}.json")

    def log_case(self, record: HardCaseRecord) -> str:
        """Writes `record` atomically to disk and prunes excess solved cases."""
        os.makedirs(self.root_dir, exist_ok=True)
        path = self._case_path(record.case_id)
        tmp_path = f"{path}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(asdict(record), f, indent=2)
        os.replace(tmp_path, path)
        self._prune_if_needed()
        return path

    def _prune_if_needed(self) -> None:
        if not os.path.isdir(self.root_dir):
            return
        files = [f for f in os.listdir(self.root_dir) if f.endswith(".json")]
        if len(files) <= self.max_cases:
            return
        cases = self.load_cases()
        # Evict highest solve_streak / oldest cases first
        cases.sort(key=lambda c: (-c.solve_streak, c.timestamp))
        to_remove = len(cases) - self.max_cases
        for c in cases[:to_remove]:
            try:
                os.remove(self._case_path(c.case_id))
            except OSError as exc:
                log_exception("evolution.replay", "hard_case_prune_error", exc, case_id=c.case_id)

    def load_cases(
        self,
        object_filter: Optional[Sequence[str]] = None,
        skill: Optional[str] = None,
    ) -> List[HardCaseRecord]:
        """Loads persisted hard cases, optionally filtering by object name and skill."""
        if not os.path.isdir(self.root_dir):
            return []
        obj_set = set(object_filter) if object_filter is not None else None
        out: List[HardCaseRecord] = []
        for fname in sorted(os.listdir(self.root_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(self.root_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                rec = HardCaseRecord(**raw)
            except Exception as exc:
                log_exception("evolution.replay", "hard_case_read_error", exc, file=fname)
                continue
            if obj_set is not None and rec.object_name not in obj_set:
                continue
            if skill is not None and rec.skill != skill:
                continue
            out.append(rec)
        return out

    def sample_weighted(
        self,
        k: int,
        rng: np.random.Generator,
        object_filter: Optional[Sequence[str]] = None,
        skill: Optional[str] = "pick",
    ) -> List[HardCaseRecord]:
        """Samples `k` hard cases with weight decaying smoothly as `solve_streak` rises."""
        if k <= 0:
            return []
        cases = self.load_cases(object_filter=object_filter, skill=skill)
        if not cases:
            return []
        weights = np.array(
            [max(0.05, float(c.weight) / (1.0 + float(c.solve_streak))) for c in cases],
            dtype=np.float64,
        )
        probs = weights / float(weights.sum())
        chosen_idx = rng.choice(len(cases), size=int(k), replace=True, p=probs)
        return [cases[int(i)] for i in chosen_idx]

    def record_outcome(self, case_id: str, passed: bool) -> None:
        """Updates `solve_streak` and priority weight on disk after evaluating `case_id`."""
        path = self._case_path(case_id)
        if not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                rec = HardCaseRecord(**json.load(f))
            if passed:
                rec.solve_streak += 1
            else:
                rec.solve_streak = 0
                rec.weight = min(5.0, max(0.5, rec.weight * 1.25))
            self.log_case(rec)
        except Exception as exc:
            log_exception("evolution.replay", "hard_case_outcome_update_error", exc, case_id=case_id)
