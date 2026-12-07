"""
Unified Verbose Diagnostic & Anomaly Logging Framework for DexGraspVLA.

Pure Python standard-library implementation (zero ML/torch/mujoco/evolution imports)
safe to use across `tactile/`, `grabability/`, `evolution/`, `physics_grasp_gui.py`,
`physics_grasp_desktop.py`, and headless tests without introducing circular imports
or GPU overhead.

Every process session automatically writes:
  - Human-readable verbose debug trace: `logs/sessions/<ts>_<app>_pid<pid>.log`
  - Structured JSON-Lines telemetry:    `logs/sessions/<ts>_<app>_pid<pid>.jsonl`
  - Latest symlinks:                    `logs/latest.log` and `logs/latest.jsonl`
  - In-memory ring buffer (`maxlen=2000`) for live Desktop GUI "Logs & Issues" streaming.
"""

import atexit
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any, Deque, Dict, List, Optional, Tuple
import warnings


_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_ROOT = os.environ.get("DEXFORGEVLA_LOG_DIR") or str(_REPO_ROOT / "logs")
DEFAULT_MAX_LOG_SESSIONS = 30


def _parse_log_level(level_val: Optional[str | int], default: int = logging.INFO) -> int:
    if isinstance(level_val, int):
        return int(level_val)
    if isinstance(level_val, str) and level_val.strip():
        up = level_val.strip().upper()
        if up.isdigit():
            return int(up)
        mapped = logging.getLevelName(up)
        if isinstance(mapped, int):
            return mapped
    return int(default)


def _infer_app_name(explicit: Optional[str] = None) -> str:
    if explicit and str(explicit).strip():
        raw = str(explicit).strip()
    elif sys.argv and sys.argv[0] and sys.argv[0] not in ("-c", "-m"):
        raw = Path(sys.argv[0]).stem or "dexgrasp"
    else:
        raw = "dexgrasp"
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in raw).strip("_")
    return cleaned[:40] or "dexgrasp"


def _json_safe(val: Any, depth: int = 0) -> Any:
    if depth > 4:
        return repr(val)[:240]
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            return str(val)
        return round(val, 6)
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, BaseException):
        return f"{type(val).__name__}: {val}"
    if isinstance(val, dict):
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 40:
                out["__truncated__"] = f"+{len(val) - 40} keys"
                break
            out[str(k)] = _json_safe(v, depth + 1)
        return out
    if isinstance(val, (list, tuple, set)):
        seq = list(val)
        if len(seq) > 24:
            return [_json_safe(x, depth + 1) for x in seq[:24]] + [f"... (+{len(seq) - 24} more)"]
        return [_json_safe(x, depth + 1) for x in seq]
    # Duck-typed numpy scalar / ndarray / torch tensor without importing heavy libraries
    if hasattr(val, "item") and callable(val.item) and getattr(val, "ndim", 0) == 0:
        try:
            return _json_safe(val.item(), depth + 1)
        except Exception:
            pass
    if hasattr(val, "shape") and hasattr(val, "tolist"):
        try:
            shape = tuple(int(s) for s in val.shape)
            total = 1
            for s in shape:
                total *= max(1, s)
            if total <= 24:
                arr = val.detach().cpu().tolist() if hasattr(val, "detach") else val.tolist()
                return _json_safe(arr, depth + 1)
            return f"<{type(val).__name__} shape={shape}>"
        except Exception:
            pass
    return repr(val)[:240]


@dataclass
class LogEntry:
    seq: int
    ts_iso: str
    elapsed_s: float
    level: str
    levelno: int
    logger: str
    thread: str
    event: str = ""
    anomaly_code: str = ""
    message: str = ""
    context: Dict[str, Any] = field(default_factory=dict)
    hint: str = ""
    traceback: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_line(self, include_context: bool = True) -> str:
        tag = f"[{self.anomaly_code}]" if self.anomaly_code else (f"[{self.event}]" if self.event else "")
        base = f"{self.ts_iso} | {self.level:<8s} | {self.logger:<22s} | {self.thread:<14s} | {tag} {self.message}".rstrip()
        if self.hint:
            base += f" | hint={self.hint}"
        if include_context and self.context:
            try:
                ctx_s = json.dumps(self.context, ensure_ascii=True, separators=(",", ":"))
            except Exception:
                ctx_s = str(self.context)
            if len(ctx_s) > 480:
                ctx_s = ctx_s[:477] + "..."
            base += f" | ctx={ctx_s}"
        if self.traceback:
            base += f"\n{self.traceback.rstrip()}"
        return base


class _DexGraspBridgeHandler(logging.Handler):
    """Forwards standard Python `logging` calls on `dexgrasp.*` into `SessionLogManager`."""

    def __init__(self, manager: "SessionLogManager"):
        super().__init__(level=logging.DEBUG)
        self.manager = manager

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if getattr(record, "_dexgrasp_emitted", False):
                return
            tb_txt = ""
            if record.exc_info:
                tb_txt = "".join(traceback.format_exception(*record.exc_info))
            self.manager.record_from_python_log(record, tb_txt)
        except Exception:
            self.handleError(record)


class SessionLogManager:
    """Thread-safe manager owning persistent `.log`/`.jsonl` files, symlinks, and UI buffer."""

    def __init__(
        self,
        app_name: str = "dexgrasp",
        log_dir: Optional[str] = None,
        console_level: Optional[str | int] = None,
        file_level: Optional[str | int] = None,
        max_sessions: Optional[int] = None,
        ring_maxlen: int = 2000,
    ):
        self.app_name = _infer_app_name(app_name)
        env_dir = os.environ.get("DEXGRASP_LOG_DIR", "").strip()
        self.log_root = Path(log_dir or env_dir or DEFAULT_LOG_ROOT).resolve()
        self.sessions_dir = self.log_root / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        env_max = os.environ.get("DEXGRASP_MAX_LOG_SESSIONS", "").strip()
        if max_sessions is not None:
            self.max_sessions = max(1, int(max_sessions))
        elif env_max.isdigit():
            self.max_sessions = max(1, int(env_max))
        else:
            self.max_sessions = DEFAULT_MAX_LOG_SESSIONS

        in_test_runner = ("unittest" in sys.modules) or ("pytest" in sys.modules)
        default_console = logging.WARNING if in_test_runner else logging.INFO
        env_con = os.environ.get("DEXGRASP_CONSOLE_LEVEL", "").strip()
        self.console_level = _parse_log_level(
            console_level if console_level is not None else (env_con or None),
            default=default_console,
        )
        env_file = os.environ.get("DEXGRASP_LOG_LEVEL", "").strip()
        self.file_level = _parse_log_level(
            file_level if file_level is not None else (env_file or None),
            default=logging.DEBUG,
        )

        self._lock = threading.RLock()
        self._local = threading.local()
        self._start_mono = time.monotonic()
        self._seq = 0
        self._entries: Deque[LogEntry] = deque(maxlen=max(100, int(ring_maxlen)))
        self._rate_limits: Dict[str, float] = {}
        self._suppressed_counts: Dict[str, int] = {}
        self._closed = False

        self.warning_count = 0
        self.error_count = 0
        self.anomaly_count = 0
        self.anomaly_by_code: Dict[str, int] = {}

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pid = os.getpid()
        base_stem = f"{stamp}_{self.app_name}_pid{pid}"
        stem = base_stem
        suffix_i = 1
        while (self.sessions_dir / f"{stem}.log").exists() or (self.sessions_dir / f"{stem}.jsonl").exists():
            stem = f"{base_stem}_{suffix_i:02d}"
            suffix_i += 1
        self.session_id = stem
        self.log_path = self.sessions_dir / f"{stem}.log"
        self.jsonl_path = self.sessions_dir / f"{stem}.jsonl"
        self.latest_log_path = self.log_root / "latest.log"
        self.latest_jsonl_path = self.log_root / "latest.jsonl"

        self._text_fp = open(self.log_path, "a", encoding="utf-8", buffering=1)
        self._jsonl_fp = open(self.jsonl_path, "a", encoding="utf-8", buffering=1)

        self._console_handler = logging.StreamHandler(sys.stderr)
        self._console_handler.setLevel(self.console_level)
        self._console_handler.setFormatter(logging.Formatter("%(message)s"))

        self._bridge_handler = _DexGraspBridgeHandler(self)
        self._root_py_logger = logging.getLogger("dexgrasp")
        self._root_py_logger.setLevel(logging.DEBUG)
        self._root_py_logger.propagate = False
        self._attach_handlers()

        self._update_latest_links()
        self._prune_old_sessions()

    def _attach_handlers(self) -> None:
        for h in list(self._root_py_logger.handlers):
            if isinstance(h, _DexGraspBridgeHandler):
                self._root_py_logger.removeHandler(h)
        self._root_py_logger.addHandler(self._bridge_handler)

    def _update_latest_links(self) -> None:
        for link_path, target_path in (
            (self.latest_log_path, self.log_path),
            (self.latest_jsonl_path, self.jsonl_path),
        ):
            rel_target = os.path.join("sessions", target_path.name)
            try:
                if link_path.is_symlink() or link_path.exists():
                    link_path.unlink()
                os.symlink(rel_target, link_path)
            except OSError:
                try:
                    link_path.write_text(f"See {target_path}\n", encoding="utf-8")
                except OSError:
                    pass

    def _prune_old_sessions(self) -> None:
        stems: Dict[str, float] = {}
        try:
            for p in self.sessions_dir.iterdir():
                if p.suffix in (".log", ".jsonl"):
                    st = p.stem
                    if st == self.session_id:
                        continue
                    try:
                        mt = p.stat().st_mtime
                    except OSError:
                        mt = 0.0
                    stems[st] = max(stems.get(st, 0.0), mt)
        except OSError:
            return
        max_old = max(0, self.max_sessions - 1)
        if len(stems) <= max_old:
            return
        ordered = sorted(stems.items(), key=lambda kv: kv[1])
        to_remove = len(ordered) - max_old
        for st, _ in ordered[:to_remove]:
            for ext in (".log", ".jsonl"):
                fp = self.sessions_dir / f"{st}{ext}"
                try:
                    if fp.exists():
                        fp.unlink()
                except OSError:
                    pass

    def _rate_limit_check_unlocked(self, key: Optional[str], min_interval_s: float) -> Tuple[bool, int]:
        if not key or float(min_interval_s) <= 0.0:
            return True, 0
        now = time.monotonic()
        last = self._rate_limits.get(key)
        if last is not None and (now - last) < float(min_interval_s):
            self._suppressed_counts[key] = self._suppressed_counts.get(key, 0) + 1
            return False, 0
        self._rate_limits[key] = now
        sup = self._suppressed_counts.pop(key, 0)
        return True, sup

    def emit(
        self,
        logger_name: str,
        event: str,
        message: str,
        *,
        level: int = logging.INFO,
        anomaly_code: str = "",
        hint: str = "",
        tb_text: str = "",
        context: Optional[Dict[str, Any]] = None,
        rate_limit_key: Optional[str] = None,
        min_interval_s: float = 0.0,
    ) -> Optional[LogEntry]:
        if self._closed:
            return None
        if getattr(self._local, "in_emit", False):
            return None
        self._local.in_emit = True
        try:
            with self._lock:
                if self._closed:
                    return None
                allowed, sup_count = self._rate_limit_check_unlocked(rate_limit_key, min_interval_s)
                if not allowed:
                    return None
                self._seq += 1
                now_utc = datetime.now(timezone.utc).astimezone()
                ts_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now_utc.microsecond // 1000:03d}"
                safe_ctx = _json_safe(context) if context else {}
                if sup_count > 0:
                    safe_ctx["suppressed_repeats"] = sup_count
                entry = LogEntry(
                    seq=self._seq,
                    ts_iso=ts_iso,
                    elapsed_s=round(time.monotonic() - self._start_mono, 4),
                    level=logging.getLevelName(int(level)),
                    levelno=int(level),
                    logger=str(logger_name or "dexgrasp"),
                    thread=threading.current_thread().name[:14],
                    event=str(event or ""),
                    anomaly_code=str(anomaly_code or ""),
                    message=str(message),
                    context=safe_ctx,
                    hint=str(hint or ""),
                    traceback=str(tb_text or ""),
                )

                self._entries.append(entry)
                if level >= logging.ERROR:
                    self.error_count += 1
                elif level >= logging.WARNING:
                    self.warning_count += 1
                if entry.anomaly_code:
                    self.anomaly_count += 1
                    self.anomaly_by_code[entry.anomaly_code] = self.anomaly_by_code.get(entry.anomaly_code, 0) + 1

                line = entry.format_line(include_context=True)
                if level >= self.file_level:
                    try:
                        self._text_fp.write(line + "\n")
                        self._jsonl_fp.write(json.dumps(entry.to_dict(), ensure_ascii=True) + "\n")
                        if level >= logging.WARNING or entry.anomaly_code:
                            self._text_fp.flush()
                            self._jsonl_fp.flush()
                    except Exception:
                        pass

                if level >= self.console_level:
                    try:
                        py_rec = logging.LogRecord(
                            name=f"dexgrasp.{entry.logger}",
                            level=level,
                            pathname=__file__,
                            lineno=0,
                            msg=entry.format_line(include_context=(level >= logging.WARNING or bool(entry.anomaly_code))),
                            args=(),
                            exc_info=None,
                        )
                        py_rec._dexgrasp_emitted = True  # type: ignore[attr-defined]
                        self._console_handler.emit(py_rec)
                    except Exception:
                        pass
                return entry
        finally:
            self._local.in_emit = False

    def record_from_python_log(self, record: logging.LogRecord, tb_text: str = "") -> Optional[LogEntry]:
        lname = record.name
        if lname.startswith("dexgrasp."):
            lname = lname[len("dexgrasp.") :]
        ctx = getattr(record, "dex_context", None)
        return self.emit(
            logger_name=lname,
            event=str(getattr(record, "dex_event", "log")),
            message=record.getMessage(),
            level=int(record.levelno),
            anomaly_code=str(getattr(record, "dex_anomaly_code", "")),
            hint=str(getattr(record, "dex_hint", "")),
            tb_text=tb_text,
            context=ctx if isinstance(ctx, dict) else None,
        )

    def get_entries_since(self, last_seq: int = 0) -> Tuple[List[LogEntry], int]:
        with self._lock:
            out = [e for e in self._entries if e.seq > int(last_seq)]
            return out, int(self._seq)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "log_path": str(self.log_path),
                "jsonl_path": str(self.jsonl_path),
                "latest_log_path": str(self.latest_log_path),
                "latest_jsonl_path": str(self.latest_jsonl_path),
                "entry_count": len(self._entries),
                "latest_seq": int(self._seq),
                "warning_count": int(self.warning_count),
                "error_count": int(self.error_count),
                "anomaly_count": int(self.anomaly_count),
                "anomaly_by_code": dict(self.anomaly_by_code),
                "closed": bool(self._closed),
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for h in list(self._root_py_logger.handlers):
                if h is self._bridge_handler:
                    self._root_py_logger.removeHandler(h)
            for stream_name in ("_text_fp", "_jsonl_fp"):
                fp = getattr(self, stream_name, None)
                if fp is not None:
                    try:
                        fp.flush()
                    except Exception:
                        pass
                    try:
                        fp.close()
                    except Exception:
                        pass
                    setattr(self, stream_name, None)


_MANAGER_LOCK = threading.RLock()
_MANAGER: Optional[SessionLogManager] = None
_HOOKS_INSTALLED = False
_ORIG_SYS_EXCEPTHOOK = sys.excepthook
_ORIG_THREAD_EXCEPTHOOK = getattr(threading, "excepthook", None)
_ORIG_SHOWWARNING = warnings.showwarning
_QT_PREV_HANDLER = None
_QT_HOOK_INSTALLED = False


def init_logging(
    app_name: Optional[str] = None,
    *,
    console_level: Optional[str | int] = None,
    file_level: Optional[str | int] = None,
    log_dir: Optional[str] = None,
    max_sessions: Optional[int] = None,
    install_hooks: bool = True,
    force_new_session: bool = False,
) -> SessionLogManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is not None and not _MANAGER._closed and not force_new_session:
            if console_level is not None:
                lvl = _parse_log_level(console_level, _MANAGER.console_level)
                _MANAGER.console_level = lvl
                _MANAGER._console_handler.setLevel(lvl)
            if install_hooks:
                install_global_hooks()
            return _MANAGER

        if _MANAGER is not None and not _MANAGER._closed and force_new_session:
            _MANAGER.close()

        mgr = SessionLogManager(
            app_name=_infer_app_name(app_name),
            log_dir=log_dir,
            console_level=console_level,
            file_level=file_level,
            max_sessions=max_sessions,
        )
        _MANAGER = mgr
        if install_hooks:
            install_global_hooks()
        mgr.emit(
            "session",
            "session_start",
            f"Initialized DexGraspVLA diagnostic logging ({mgr.app_name})",
            level=logging.INFO,
            context={
                "log_path": str(mgr.log_path),
                "jsonl_path": str(mgr.jsonl_path),
                "console_level": logging.getLevelName(mgr.console_level),
                "file_level": logging.getLevelName(mgr.file_level),
                "pid": os.getpid(),
                "argv": sys.argv[:8],
            },
        )
        return mgr


def get_log_manager() -> SessionLogManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None or _MANAGER._closed:
            return init_logging(app_name=_infer_app_name(None), install_hooks=False)
        return _MANAGER


def _shutdown_global_manager() -> None:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is not None and not _MANAGER._closed:
            _MANAGER.close()


atexit.register(_shutdown_global_manager)


def get_logger(name: str) -> logging.Logger:
    get_log_manager()
    clean = str(name or "app").lstrip(".")
    if clean.startswith("dexgrasp."):
        return logging.getLogger(clean)
    return logging.getLogger(f"dexgrasp.{clean}")


def log_event(
    logger_name: str,
    event: str,
    message: str,
    *,
    level: int = logging.INFO,
    rate_limit_key: Optional[str] = None,
    min_interval_s: float = 0.0,
    **context: Any,
) -> Optional[LogEntry]:
    mgr = get_log_manager()
    return mgr.emit(
        logger_name=logger_name,
        event=event,
        message=message,
        level=level,
        context=context or None,
        rate_limit_key=rate_limit_key,
        min_interval_s=min_interval_s,
    )


def log_anomaly(
    logger_name: str,
    code: str,
    message: str,
    *,
    severity: str = "WARNING",
    hint: str = "",
    rate_limit_key: Optional[str] = None,
    min_interval_s: float = 0.0,
    **context: Any,
) -> Optional[LogEntry]:
    mgr = get_log_manager()
    lvl = _parse_log_level(severity, logging.WARNING)
    if lvl < logging.WARNING:
        lvl = logging.WARNING
    return mgr.emit(
        logger_name=logger_name,
        event="anomaly",
        message=message,
        level=lvl,
        anomaly_code=str(code or "ANOMALY"),
        hint=hint,
        context=context or None,
        rate_limit_key=rate_limit_key,
        min_interval_s=min_interval_s,
    )


def log_exception(
    logger_name: str,
    event: str,
    exc: BaseException,
    *,
    message: str = "",
    level: int = logging.WARNING,
    anomaly_code: str = "",
    hint: str = "",
    rate_limit_key: Optional[str] = None,
    min_interval_s: float = 0.0,
    **context: Any,
) -> Optional[LogEntry]:
    mgr = get_log_manager()
    tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    msg = message.strip() or f"{type(exc).__name__}: {exc}"
    ctx = dict(context)
    ctx.setdefault("exc_type", type(exc).__name__)
    ctx.setdefault("exc_msg", str(exc)[:300])
    return mgr.emit(
        logger_name=logger_name,
        event=event,
        message=msg,
        level=level,
        anomaly_code=anomaly_code or event.upper(),
        hint=hint,
        tb_text=tb_str,
        context=ctx,
        rate_limit_key=rate_limit_key,
        min_interval_s=min_interval_s,
    )


def install_global_hooks() -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    def _sys_hook(exc_type, exc_value, exc_tb):
        try:
            if issubclass(exc_type, KeyboardInterrupt):
                log_event("runtime", "keyboard_interrupt", "Process interrupted by KeyboardInterrupt", level=logging.INFO)
            else:
                tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
                get_log_manager().emit(
                    logger_name="runtime",
                    event="uncaught_exception",
                    message=f"Uncaught {exc_type.__name__}: {exc_value}",
                    level=logging.ERROR,
                    anomaly_code="UNCAUGHT_EXCEPTION",
                    tb_text=tb_str,
                )
        except Exception:
            pass
        _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook

    if _ORIG_THREAD_EXCEPTHOOK is not None and hasattr(threading, "excepthook"):
        def _thread_hook(args):
            try:
                tb_str = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
                tname = getattr(args.thread, "name", "unknown")
                get_log_manager().emit(
                    logger_name="runtime",
                    event="uncaught_thread_exception",
                    message=f"Uncaught exception in thread {tname}: {args.exc_type.__name__}: {args.exc_value}",
                    level=logging.ERROR,
                    anomaly_code="UNCAUGHT_THREAD_EXCEPTION",
                    tb_text=tb_str,
                    context={"thread_name": tname},
                )
            except Exception:
                pass
            _ORIG_THREAD_EXCEPTHOOK(args)

        threading.excepthook = _thread_hook

    def _warn_hook(message, category, filename, lineno, file=None, line=None):
        try:
            cname = getattr(category, "__name__", str(category))
            mgr = get_log_manager()
            mgr.emit(
                logger_name="warnings",
                event="python_warning",
                message=f"{cname}: {message}",
                level=logging.WARNING,
                anomaly_code="PYTHON_WARNING",
                context={"category": cname, "file": os.path.basename(str(filename)), "line": int(lineno)},
                rate_limit_key=f"pywarn:{cname}:{os.path.basename(str(filename))}:{lineno}",
                min_interval_s=5.0,
            )
        except Exception:
            pass
        _ORIG_SHOWWARNING(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = _warn_hook


def install_qt_message_handler() -> bool:
    """Routes PySide6 Qt runtime warnings/errors into the unified diagnostic logger."""
    global _QT_PREV_HANDLER, _QT_HOOK_INSTALLED
    if _QT_HOOK_INSTALLED:
        return True
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except Exception:
        return False

    def _qt_handler(mode, ctx, msg):
        try:
            text = str(msg)
            if mode == QtMsgType.QtDebugMsg:
                log_event("qt", "qt_debug", text, level=logging.DEBUG, rate_limit_key=f"qtd:{text[:48]}", min_interval_s=5.0)
            elif mode == QtMsgType.QtInfoMsg:
                log_event("qt", "qt_info", text, level=logging.INFO)
            elif mode == QtMsgType.QtWarningMsg:
                if "textinput" in text.lower():
                    log_event("qt", "qt_wayland_noise", text, level=logging.DEBUG, rate_limit_key="qt_ti", min_interval_s=30.0)
                else:
                    log_anomaly("qt", "QT_RUNTIME_WARNING", text, severity="WARNING", rate_limit_key=f"qtw:{text[:48]}", min_interval_s=2.0)
            else:
                log_anomaly("qt", "QT_RUNTIME_ERROR", text, severity="ERROR", context={"file": getattr(ctx, "file", ""), "line": getattr(ctx, "line", 0)})
        except Exception:
            pass
        if callable(_QT_PREV_HANDLER):
            try:
                _QT_PREV_HANDLER(mode, ctx, msg)
            except Exception:
                pass

    _QT_PREV_HANDLER = qInstallMessageHandler(_qt_handler)
    _QT_HOOK_INSTALLED = True
    return True


class GraspFailureTracker:
    """
    Tracks consecutive grab failures on the active target object across retries and
    separate manual executions, producing structured root-cause diagnoses.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._consecutive_by_target: Dict[Tuple[str, str], int] = {}
        self.total_picks = 0
        self.total_failures = 0

    def reset_target(self, body_name: str, shape_label: str = "") -> None:
        key = (str(body_name or ""), str(shape_label or ""))
        with self._lock:
            self._consecutive_by_target.pop(key, None)

    @staticmethod
    def diagnose_pick_failure(
        *,
        peak_cm: float,
        lift_cm: float,
        sc: int,
        sh: int,
        max_force_N: float,
        final_two_sided: bool,
        final_opp_deg: float,
        lift_two_sided_frac: float,
        mass_kg: float,
        friction_mu: float,
        obj_z: float,
        plan_topology: str = "",
        plan_success: bool = True,
        plan_sim_verified: bool = False,
        plan_q1: float = 0.0,
        shield_reasons: Optional[List[str]] = None,
        sc_pairs: Optional[List[Any]] = None,
        max_arm_track_err: float = 0.0,
        max_hand_track_err: float = 0.0,
        descend_probe_xy_drift_cm: float = 0.0,
        max_target_force_N: Optional[float] = None,
    ) -> List[Dict[str, str]]:
        diagnoses: List[Dict[str, str]] = []
        target_force = float(max_force_N if max_target_force_N is None else max_target_force_N)

        if plan_topology == "fallback_top" or (not plan_success):
            diagnoses.append({
                "code": "FALLBACK_TOP_PLAN_USED",
                "detail": f"topology={plan_topology or 'unknown'}, plan_success={plan_success}, Q1={plan_q1:.2f}",
                "hint": "IK/clearance rejected all main grasp seeds; check clutter, table clearance, or try VF/Manifold + Grasp Seed.",
            })
        if not plan_sim_verified:
            diagnoses.append({
                "code": "PLAN_NOT_SIM_VERIFIED",
                "detail": "Selected grasp candidate did not pass Top-K micro-sim lift verification.",
                "hint": "Enable Micro-Sim verification or pick a verified candidate row / increment Grasp Seed.",
            })
        if float(friction_mu) < 0.35:
            diagnoses.append({
                "code": "LOW_FRICTION_SURFACE",
                "detail": f"Target friction mu={friction_mu:.2f} (< 0.35), narrow Coulomb friction cone.",
                "hint": "Use enveloping / 2-sided opposing grasp or increase Grip Force Override.",
            })
        if float(mass_kg) > 0.30:
            diagnoses.append({
                "code": "HEAVY_OBJECT_MARGIN",
                "detail": f"Target mass={mass_kg:.3f} kg (> 0.30 kg).",
                "hint": "CoM-centered multi-finger power wrap or higher grip scale needed to hold weight.",
            })
        if target_force < 0.5:
            diagnoses.append({
                "code": "ZERO_CONTACT_MISS",
                "detail": f"Peak hand-to-target force was only {target_force:.2f} N (< 0.5 N; total hand force={max_force_N:.1f} N).",
                "hint": "Hand closed in empty air or hit table instead of target; check IK error & pre-knock drift.",
            })
        elif float(lift_cm) >= 5.0 and (not final_two_sided):
            diagnoses.append({
                "code": "ONE_FINGER_CHEAT_DETECTED",
                "detail": f"Object rose {lift_cm:+.1f} cm without 2-sided opposition (opp={final_opp_deg:.0f} deg).",
                "hint": "Non-opposing contact / finger hook artifact; enforce opposing thumb-vs-finger closure.",
            })
        elif (not final_two_sided) or float(lift_two_sided_frac) < 0.5:
            diagnoses.append({
                "code": "NO_TWO_SIDED_CONTACT",
                "detail": f"final_two_sided={final_two_sided}, opp={final_opp_deg:.0f} deg, lift_2s_frac={lift_two_sided_frac:.2f}.",
                "hint": "Thumb and fingers failed to establish >=110 deg opposing force pair around object.",
            })
        if (float(peak_cm) - float(lift_cm)) >= 3.0:
            diagnoses.append({
                "code": "MID_LIFT_SLIP_OR_DROP",
                "detail": f"Peaked at {peak_cm:+.1f} cm then dropped to {lift_cm:+.1f} cm during Lift/Hold.",
                "hint": "Insufficient normal squeeze or off-CoM torque caused slip after breaking table contact.",
            })
        if float(descend_probe_xy_drift_cm) >= 1.5:
            diagnoses.append({
                "code": "PRE_GRASP_KNOCK_DISPLACEMENT",
                "detail": f"Object displaced {descend_probe_xy_drift_cm:.1f} cm XY during Descend / Contact & Feel before Squeeze.",
                "hint": "Fingers/palm bumped target off aim point prior to closing; check standoff/preshape clearance.",
            })
        if int(sh) > 0:
            reasons_s = ", ".join(shield_reasons or []) or "unknown"
            diagnoses.append({
                "code": "SHIELD_BACKOFF_TRIGGERED",
                "detail": f"TactileSafetyShield triggered {sh} times (reasons={reasons_s}).",
                "hint": "Arm/hand pulled back to avoid excessive arm skin force or self-collision, opening the grip.",
            })
        if int(sc) > 0:
            diagnoses.append({
                "code": "DANGEROUS_SELF_COLLISION",
                "detail": f"Detected {sc} dangerous hand-to-arm / arm-to-arm self-collision ticks (pairs={sc_pairs or []}).",
                "hint": "IK branch folded near arm links; pick another seed or higher wrist-cam clearance candidate.",
            })
        if float(max_arm_track_err) > 0.25 or float(max_hand_track_err) > 0.45:
            diagnoses.append({
                "code": "HIGH_JOINT_TRACKING_ERROR",
                "detail": f"max_arm_err={max_arm_track_err:.3f} rad, max_hand_err={max_hand_track_err:.3f} rad.",
                "hint": "Actuators saturated or blocked against obstacle/table during trajectory.",
            })
        if float(obj_z) < -0.15:
            diagnoses.append({
                "code": "OBJECT_FELL_OFF_TABLE",
                "detail": f"Target z={obj_z:.3f} m is below table/bin bounds.",
                "hint": "Object rolled or was knocked off workbench; spawn/reset pose.",
            })
        return diagnoses

    def record_pick_outcome(
        self,
        *,
        target_body: str,
        target_shape: str,
        success: bool,
        peak_cm: float,
        lift_cm: float,
        sc: int,
        sh: int,
        max_force_N: float,
        final_two_sided: bool,
        final_opp_deg: float,
        lift_two_sided_frac: float,
        attempts_run: int,
        mass_kg: float,
        friction_mu: float,
        obj_z: float,
        plan_topology: str = "",
        plan_success: bool = True,
        plan_sim_verified: bool = False,
        plan_q1: float = 0.0,
        shield_reasons: Optional[List[str]] = None,
        sc_pairs: Optional[List[Any]] = None,
        max_arm_track_err: float = 0.0,
        max_hand_track_err: float = 0.0,
        descend_probe_xy_drift_cm: float = 0.0,
        reflex_mode: str = "OFF",
        phase_summaries: Optional[List[Dict[str, Any]]] = None,
        hard_case_path: str = "",
        max_target_force_N: Optional[float] = None,
    ) -> Dict[str, Any]:
        key = (str(target_body or ""), str(target_shape or ""))
        with self._lock:
            self.total_picks += 1
            if success:
                self._consecutive_by_target[key] = 0
                report = {
                    "failed": False,
                    "consecutive_failures": 0,
                    "anomaly_code": "",
                    "diagnoses": [],
                    "phase_summaries": phase_summaries or [],
                }
                log_event(
                    "studio.pick",
                    "pick_succeeded",
                    f"Pick succeeded for '{target_shape or target_body}': peak={peak_cm:+.1f}cm, final={lift_cm:+.1f}cm, opp={final_opp_deg:.0f}deg, reflex={reflex_mode}",
                    level=logging.INFO,
                    topology=plan_topology,
                    attempts=int(attempts_run),
                    sc=int(sc),
                    sh=int(sh),
                    max_force_N=round(float(max_force_N), 2),
                    max_target_force_N=round(float(max_force_N if max_target_force_N is None else max_target_force_N), 2),
                )
                return report

            self.total_failures += 1
            consec = self._consecutive_by_target.get(key, 0) + 1
            self._consecutive_by_target[key] = consec

        diagnoses = self.diagnose_pick_failure(
            peak_cm=peak_cm,
            lift_cm=lift_cm,
            sc=sc,
            sh=sh,
            max_force_N=max_force_N,
            final_two_sided=final_two_sided,
            final_opp_deg=final_opp_deg,
            lift_two_sided_frac=lift_two_sided_frac,
            mass_kg=mass_kg,
            friction_mu=friction_mu,
            obj_z=obj_z,
            plan_topology=plan_topology,
            plan_success=plan_success,
            plan_sim_verified=plan_sim_verified,
            plan_q1=plan_q1,
            shield_reasons=shield_reasons,
            sc_pairs=sc_pairs,
            max_arm_track_err=max_arm_track_err,
            max_hand_track_err=max_hand_track_err,
            descend_probe_xy_drift_cm=descend_probe_xy_drift_cm,
            max_target_force_N=max_target_force_N,
        )
        diag_codes = [d["code"] for d in diagnoses]
        is_repeated = (consec >= 2) or (int(attempts_run) >= 2)
        anom_code = "REPEATED_GRAB_FAILURE" if is_repeated else "GRASP_EXECUTION_FAILED"
        severity = "ERROR" if is_repeated else "WARNING"
        hints_joined = "; ".join(d["hint"] for d in diagnoses[:3]) or "Inspect phase_summaries and VR/Micro-Sim candidates."
        target_f = float(max_force_N if max_target_force_N is None else max_target_force_N)

        log_anomaly(
            "studio.pick",
            anom_code,
            (
                f"{'Repeated' if is_repeated else 'Pick'} failure #{consec} on '{target_shape or target_body}' "
                f"(attempts={attempts_run}, topo={plan_topology}): peak={peak_cm:+.1f}cm, final={lift_cm:+.1f}cm, "
                f"2S={final_two_sided}({final_opp_deg:.0f}deg), Ftarget={target_f:.1f}N, Fhand={max_force_N:.1f}N, SC={sc}, SH={sh} | "
                f"causes={diag_codes}"
            ),
            severity=severity,
            hint=hints_joined,
            target_body=target_body,
            target_shape=target_shape,
            consecutive_failures=consec,
            attempts_run=int(attempts_run),
            mass_kg=round(float(mass_kg), 4),
            friction_mu=round(float(friction_mu), 3),
            obj_z=round(float(obj_z), 4),
            reflex_mode=reflex_mode,
            diagnoses=diagnoses,
            phase_summaries=phase_summaries or [],
            hard_case_path=hard_case_path,
        )
        return {
            "failed": True,
            "consecutive_failures": consec,
            "anomaly_code": anom_code,
            "diagnoses": diagnoses,
            "phase_summaries": phase_summaries or [],
        }
