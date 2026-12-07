"""
Zero-ML, pure-stdlib unified diagnostic logging and grasp failure root-cause tracking.
"""

from diagnostics.verbose_logger import (
    DEFAULT_MAX_LOG_SESSIONS,
    GraspFailureTracker,
    LogEntry,
    SessionLogManager,
    get_log_manager,
    get_logger,
    init_logging,
    install_global_hooks,
    install_qt_message_handler,
    log_anomaly,
    log_event,
    log_exception,
)

__all__ = [
    "DEFAULT_MAX_LOG_SESSIONS",
    "GraspFailureTracker",
    "LogEntry",
    "SessionLogManager",
    "get_log_manager",
    "get_logger",
    "init_logging",
    "install_global_hooks",
    "install_qt_message_handler",
    "log_anomaly",
    "log_event",
    "log_exception",
]
