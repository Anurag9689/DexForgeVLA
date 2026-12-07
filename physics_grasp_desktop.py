#!/usr/bin/env python3
"""
Integrated Native Desktop Studio GUI (PySide6 Qt 6 + Embedded HD Live MuJoCo 3D Viewport)
for DexGraspVLA's Physics-Driven Graspability & Manipulation Synthesizer.

Launch:
  /home/anurag/miniconda3/envs/dex/bin/python physics_grasp_desktop.py
  or via:
  /home/anurag/miniconda3/envs/dex/bin/python physics_grasp_gui.py
"""

import os
import sys

if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("CUDA_CACHE_DISABLE", "0")
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.wayland.textinput=false")

import argparse
import html
import logging
import sys
import threading
import time
import traceback
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QProgressBar,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from diagnostics.verbose_logger import (
    get_log_manager,
    init_logging,
    install_qt_message_handler,
    log_event,
    log_exception,
)

from physics_grasp_gui import (
    DEFAULT_USDCRAFT_CATALOG,
    GRASP_ENGINE_CHOICES,
    OBJECT_CHOICES,
    PLACE_PRESETS,
    POSE_PRESETS,
    TOPOLOGY_CHOICES,
    VF_FIELD_TYPE_CHOICES,
    VF_PRESET_CHOICES,
    VF_SOLVER_CHOICES,
    PhysicsGraspStudio,
    list_usdcraft_assets,
)
from tactile.grasp_manifold_sampler import GRIP_STYLE_CHOICES, UNUSED_POSTURE_CHOICES, format_finger_label
from tactile.human_grasp_snapshots import (
    ARCHETYPE_NAMES,
    ARCHETYPE_PRESETS,
    DEFAULT_SNAPSHOT_DIR,
    FRANKA_JOINT_LABELS,
    HumanEigengraspModel,
    HumanGraspKeyframe,
    SHADOW_JOINT_LABELS_BY_DIGIT,
    SnapshotLibrary,
    ensure_starter_archetypes,
)
from teleop import FRANKA_ACT_LOWER, FRANKA_ACT_UPPER, SHADOW_ACT_LOWER, SHADOW_ACT_UPPER


STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: 12px;
}
QScrollArea {
    border: none;
    background-color: #0d1117;
}
QSplitter::handle {
    background-color: #21262d;
}
QSplitter::handle:horizontal {
    width: 5px;
}
QSplitter::handle:vertical {
    height: 5px;
}
QSplitter::handle:hover {
    background-color: #38bdf8;
}
QGroupBox {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #7dd3fc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: #38bdf8;
}
QFrame#HeaderBar, QFrame#TelemetryStrip, QFrame#ToolbarCard {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}
QLabel#BrandTitle {
    font-size: 15px;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#TargetPill {
    background-color: #1c2430;
    border: 1px solid #2d3b4e;
    border-radius: 6px;
    padding: 4px 10px;
    color: #7dd3fc;
    font-weight: 600;
}
QLabel#MutedLabel {
    color: #8b949e;
    font-size: 11px;
}
QLabel#MetricValue {
    font-family: "JetBrains Mono", "Consolas", monospace;
    font-size: 13px;
    font-weight: 700;
    color: #f0f6fc;
}
QLabel#ValueBadge {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 1px 4px;
    font-family: "JetBrains Mono", "Consolas", monospace;
    font-size: 11px;
    color: #c9d1d9;
    min-width: 44px;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 8px;
    color: #f0f6fc;
    min-height: 22px;
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #58a6ff;
}
QComboBox QAbstractItemView {
    background-color: #161b22;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    color: #f0f6fc;
}
QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
    color: #e6edf3;
    font-weight: 600;
    min-height: 22px;
}
QPushButton:hover {
    background-color: #292f38;
    border-color: #58a6ff;
}
QPushButton:pressed {
    background-color: #1a2029;
}
QPushButton:checked {
    background-color: #16324f;
    border-color: #38bdf8;
    color: #7dd3fc;
}
QPushButton:disabled {
    color: #6e7681;
    background-color: #161b22;
    border-color: #21262d;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border: 1px solid #38bdf8;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#ExecBtn {
    background-color: #059669;
    border: 1px solid #10b981;
    color: #ffffff;
}
QPushButton#ExecBtn:hover {
    background-color: #047857;
}
QPushButton#StopBtn {
    background-color: #991b1b;
    border: 1px solid #ef4444;
    color: #ffffff;
}
QPushButton#StopBtn:hover {
    background-color: #7f1d1d;
}
QPushButton#SmallPresetBtn {
    padding: 3px 8px;
    font-size: 11px;
}
QMenu {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px;
    color: #e6edf3;
}
QMenu::item {
    padding: 5px 22px 5px 10px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #1f6feb;
    color: #ffffff;
}
QMenu::separator {
    height: 1px;
    background: #30363d;
    margin: 4px 6px;
}
QCheckBox, QRadioButton {
    spacing: 6px;
    color: #c9d1d9;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #21262d;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #7dd3fc;
    border: 1px solid #0284c7;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 8px;
    background-color: #161b22;
    padding: 6px;
}
QTabBar::tab {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 4px 5px;
    margin-right: 2px;
    color: #8b949e;
    font-size: 11px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #21262d;
    color: #38bdf8;
    border-color: #38bdf8;
}
QTableWidget {
    background-color: #0d1117;
    alternate-background-color: #121821;
    border: 1px solid #30363d;
    border-radius: 6px;
    gridline-color: #21262d;
    selection-background-color: #154d71;
    selection-color: #ffffff;
    font-size: 11px;
}
QHeaderView::section {
    background-color: #21262d;
    color: #8b949e;
    border: none;
    border-right: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    padding: 4px 6px;
    font-weight: 600;
}
QProgressBar {
    background-color: #0d1117;
    border: 1px solid #30363d;
    border-radius: 4px;
    height: 12px;
    text-align: center;
    font-size: 10px;
    color: #e6edf3;
}
QProgressBar::chunk {
    background-color: #10b981;
    border-radius: 3px;
}
QStatusBar {
    background-color: #161b22;
    border-top: 1px solid #30363d;
    color: #c9d1d9;
}
"""


class SliderField(QWidget):
    """Compact labeled slider + monospace numeric value badge."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
        fmt: str = "{:.2f}",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.step = float(step)
        self.scale = 1.0 / self.step
        self.fmt = fmt

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(6)

        self.lbl = QLabel(label)
        self.lbl.setFixedWidth(86)
        self.lbl.setStyleSheet("color: #c9d1d9;")
        layout.addWidget(self.lbl)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(int(round(self.minimum * self.scale)))
        self.slider.setMaximum(int(round(self.maximum * self.scale)))
        self.slider.setSingleStep(1)
        layout.addWidget(self.slider, stretch=1)

        self.badge = QLabel()
        self.badge.setObjectName("ValueBadge")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.badge)

        self.slider.valueChanged.connect(self._on_int_changed)
        self.set_value(value, emit=False)

    def _on_int_changed(self, iv: int) -> None:
        val = iv / self.scale
        self.badge.setText(self.fmt.format(val))
        self.valueChanged.emit(float(val))

    def value(self) -> float:
        return float(self.slider.value() / self.scale)

    def set_value(self, val: float, emit: bool = False) -> None:
        clamped = max(self.minimum, min(self.maximum, float(val)))
        iv = int(round(clamped * self.scale))
        if not emit:
            self.slider.blockSignals(True)
        self.slider.setValue(iv)
        self.badge.setText(self.fmt.format(iv / self.scale))
        if not emit:
            self.slider.blockSignals(False)


class StudioActionWorker(QThread):
    """Runs slow physics/planning operations off the Qt main thread while emitting live telemetry."""

    telemetry = Signal(dict)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        fn: Callable[[Callable[[Dict[str, object]], None]], object],
        parent: Optional[QWidget] = None,
        action_label: str = "worker",
    ):
        super().__init__(parent)
        self.fn = fn
        self.action_label = str(action_label)

    def run(self) -> None:
        try:
            res = self.fn(lambda d: self.telemetry.emit(d))
            self.finished_ok.emit(res)
        except Exception as exc:
            log_exception(
                "desktop.worker",
                "DESKTOP_WORKER_FAILED",
                exc,
                message=f"Desktop background worker '{self.action_label}' failed: {exc}",
                level=logging.ERROR,
                action_label=self.action_label,
            )
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


class MuJoCoViewportWidget(QWidget):
    """Embedded HD live MuJoCo 3D viewport with smooth mouse orbit, pan, zoom, and HUD overlay."""

    cameraChanged = Signal()

    def __init__(self, studio: PhysicsGraspStudio, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.studio = studio
        self.setMouseTracking(True)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._qimage: Optional[QImage] = None
        self._frame_shape: Tuple[int, int] = (960, 640)
        self._render_w = 960
        self._render_h = 640
        self._fps_ema = 0.0
        self._last_frame_ts = time.perf_counter()

        self._mode_text = "LIVE SIMULATION"
        self._mode_color = QColor("#38bdf8")

        self._drag_btn: Optional[Qt.MouseButton] = None
        self._last_pos = None

    def desired_render_size(self) -> Tuple[int, int]:
        return self._render_w, self._render_h

    def set_mode_badge(self, text: str, hex_color: str) -> None:
        self._mode_text = text
        self._mode_color = QColor(hex_color)
        self.update()

    def refresh_frame(self, rgb: np.ndarray) -> None:
        if rgb is None or rgb.ndim != 3:
            return
        h, w, _ = rgb.shape
        rgb_c = np.ascontiguousarray(rgb)
        self._qimage = QImage(rgb_c.tobytes(), w, h, rgb_c.strides[0], QImage.Format.Format_RGB888).copy()
        self._frame_shape = (w, h)
        now = time.perf_counter()
        dt = max(1e-3, now - self._last_frame_ts)
        self._last_frame_ts = now
        inst_fps = min(120.0, 1.0 / dt)
        self._fps_ema = inst_fps if self._fps_ema <= 0.1 else (0.85 * self._fps_ema + 0.15 * inst_fps)
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        w = max(480, min(1440, (self.width() // 8) * 8))
        h = max(320, min(900, (self.height() // 8) * 8))
        if (w, h) != (self._render_w, self._render_h):
            self._render_w, self._render_h = w, h
            self.cameraChanged.emit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#090d13"))

        if self._qimage is not None and not self._qimage.isNull():
            target = self.rect()
            scaled = self._qimage.size().scaled(target.size(), Qt.AspectRatioMode.KeepAspectRatio)
            x = (target.width() - scaled.width()) // 2
            y = (target.height() - scaled.height()) // 2
            painter.drawImage(QRect(x, y, scaled.width(), scaled.height()), self._qimage)

        # Top-left mode badge
        badge_font = QFont("Inter", 9, QFont.Weight.Bold)
        painter.setFont(badge_font)
        fm = painter.fontMetrics()
        mode_w = fm.horizontalAdvance(self._mode_text) + 28
        pill = QRect(12, 12, mode_w, 26)
        painter.setBrush(QColor(13, 17, 23, 200))
        painter.setPen(QPen(self._mode_color, 1))
        painter.drawRoundedRect(pill, 6, 6)
        painter.setBrush(self._mode_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(20, 21, 8, 8)
        painter.setPen(QColor("#f0f6fc"))
        painter.drawText(34, 29, self._mode_text)

        # Top-right resolution + FPS pill
        info_txt = f"{self._frame_shape[0]}x{self._frame_shape[1]}  •  {self._fps_ema:.0f} FPS"
        info_w = fm.horizontalAdvance(info_txt) + 20
        r_pill = QRect(max(12, self.width() - info_w - 12), 12, info_w, 26)
        painter.setBrush(QColor(13, 17, 23, 195))
        painter.setPen(QPen(QColor("#30363d"), 1))
        painter.drawRoundedRect(r_pill, 6, 6)
        painter.setPen(QColor("#8b949e"))
        painter.drawText(r_pill, Qt.AlignmentFlag.AlignCenter, info_txt)

        # Bottom-left interaction hint
        hint_txt = "LMB: Orbit   •   RMB: Pan   •   Scroll / MMB: Zoom   •   Double-Click: Focus Object"
        hint_w = fm.horizontalAdvance(hint_txt) + 20
        b_pill = QRect(12, max(44, self.height() - 34), hint_w, 22)
        painter.setBrush(QColor(13, 17, 23, 175))
        painter.setPen(QPen(QColor("#30363d"), 1))
        painter.drawRoundedRect(b_pill, 5, 5)
        painter.setPen(QColor("#8b949e"))
        painter.drawText(b_pill, Qt.AlignmentFlag.AlignCenter, hint_txt)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._drag_btn = event.button()
        self._last_pos = event.position()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_btn = None
        self._last_pos = None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_btn is None or self._last_pos is None:
            return
        pos = event.position()
        dx = float(pos.x() - self._last_pos.x())
        dy = float(pos.y() - self._last_pos.y())
        self._last_pos = pos
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if self._drag_btn == Qt.MouseButton.LeftButton:
            self.studio.orbit_camera(dx, dy, shift=shift)
        elif self._drag_btn == Qt.MouseButton.RightButton:
            self.studio.pan_camera(dx, dy, shift=shift)
        elif self._drag_btn == Qt.MouseButton.MiddleButton:
            self.studio.zoom_camera(1.0 + dy * 0.004)
        self.cameraChanged.emit()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            factor = 0.90 if delta > 0 else 1.11
            self.studio.zoom_camera(factor)
            self.cameraChanged.emit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.studio.focus_target_camera()
            self.cameraChanged.emit()


import os as _os
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QGridLayout,
    QHeaderView,
    QScrollArea,
)
from physics_grasp_gui import (
    AB_SHOWCASE_PRESETS,
    canonical_to_object_choice,
    discover_neural_checkpoints,
    load_three_era_benchmarks,
    load_video_frames_rgb,
)


def _rgb_to_qpixmap(rgb: np.ndarray, max_w: int, max_h: int) -> Optional[QPixmap]:
    if rgb is None or not isinstance(rgb, np.ndarray) or rgb.ndim != 3:
        return None
    h, w, _ = rgb.shape
    rc = np.ascontiguousarray(rgb)
    qi = QImage(rc.tobytes(), w, h, rc.strides[0], QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qi).scaled(
        max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


class VideoPreviewDialog(QDialog):
    """Lightweight in-app player for Era-1 Colab MP4 evaluation rollouts."""

    def __init__(
        self,
        video_path: str,
        title: str = "Era 1 Rollout Replay",
        summary: str = "",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(740, 580)
        self.setStyleSheet(STUDIO_QSS)
        self._frames, self._fps = load_video_frames_rgb(video_path, max_frames=240, target_width=640)
        self._idx = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        lbl_head = QLabel(title)
        lbl_head.setStyleSheet("font-size: 14px; font-weight: 700; color: #f0f6fc;")
        root.addWidget(lbl_head)

        if summary:
            lbl_sub = QLabel(summary)
            lbl_sub.setObjectName("MutedLabel")
            lbl_sub.setWordWrap(True)
            root.addWidget(lbl_sub)

        self.lbl_canvas = QLabel("No frames decoded.")
        self.lbl_canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_canvas.setMinimumSize(640, 420)
        self.lbl_canvas.setStyleSheet("background-color: #090d12; border: 1px solid #30363d; border-radius: 6px;")
        root.addWidget(self.lbl_canvas, stretch=1)

        ctrl = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._on_play_toggled)
        ctrl.addWidget(self.btn_play)

        btn_prev = QPushButton("< Prev")
        btn_prev.clicked.connect(lambda: self._step(-1))
        ctrl.addWidget(btn_prev)

        btn_next = QPushButton("Next >")
        btn_next.clicked.connect(lambda: self._step(+1))
        ctrl.addWidget(btn_next)

        self.sl_frame = QSlider(Qt.Orientation.Horizontal)
        self.sl_frame.setRange(0, max(0, len(self._frames) - 1))
        self.sl_frame.valueChanged.connect(self._on_slider)
        ctrl.addWidget(self.sl_frame, stretch=1)

        self.lbl_count = QLabel(f"0 / {len(self._frames)}")
        self.lbl_count.setObjectName("ValueBadge")
        ctrl.addWidget(self.lbl_count)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        ctrl.addWidget(btn_close)
        root.addLayout(ctrl)

        self._timer = QTimer(self)
        self._timer.setInterval(max(30, int(round(1000.0 / max(4.0, self._fps)))))
        self._timer.timeout.connect(self._on_tick)
        self._show_frame(0)

    def _show_frame(self, idx: int) -> None:
        if not self._frames:
            return
        self._idx = max(0, min(int(idx), len(self._frames) - 1))
        pix = _rgb_to_qpixmap(self._frames[self._idx], 680, 450)
        if pix is not None:
            self.lbl_canvas.setPixmap(pix)
        self.sl_frame.blockSignals(True)
        self.sl_frame.setValue(self._idx)
        self.sl_frame.blockSignals(False)
        self.lbl_count.setText(f"{self._idx + 1} / {len(self._frames)}")

    def _step(self, delta: int) -> None:
        self.btn_play.setChecked(False)
        if self._frames:
            self._show_frame((self._idx + delta) % len(self._frames))

    def _on_slider(self, val: int) -> None:
        self.btn_play.setChecked(False)
        self._show_frame(val)

    def _on_play_toggled(self, checked: bool) -> None:
        if checked and len(self._frames) > 1:
            if self._idx >= len(self._frames) - 1:
                self._show_frame(0)
            self.btn_play.setText("Pause")
            self._timer.start()
        else:
            self._timer.stop()
            self.btn_play.setText("Play")

    def _on_tick(self) -> None:
        if not self._frames:
            self.btn_play.setChecked(False)
            return
        if self._idx >= len(self._frames) - 1:
            self.btn_play.setChecked(False)
            return
        self._show_frame(self._idx + 1)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)


class SideBySideReplayDialog(QDialog):
    """Synchronized dual-panel replay dialog comparing System A vs System B on identical scene."""

    def __init__(self, ab_result: Dict[str, object], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.ab_result = ab_result
        arm_a = ab_result.get("before", {}) if isinstance(ab_result.get("before"), dict) else {}
        arm_b = ab_result.get("after", {}) if isinstance(ab_result.get("after"), dict) else {}
        self._frames_a: List[np.ndarray] = list(arm_a.get("frames") or [])
        self._frames_b: List[np.ndarray] = list(arm_b.get("frames") or [])
        self._telem_a: List[Dict[str, object]] = list(arm_a.get("frame_telem") or [])
        self._telem_b: List[Dict[str, object]] = list(arm_b.get("frame_telem") or [])
        self._total = max(len(self._frames_a), len(self._frames_b), 0)
        self._idx = 0

        obj_name = str(ab_result.get("object", "--"))
        skill_name = str(ab_result.get("skill", "pick")).upper()
        self.setWindowTitle(f"A/B Replay — {obj_name} ({skill_name})")
        self.resize(1040, 560)
        self.setStyleSheet(STUDIO_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        verdict = str(ab_result.get("verdict_text", "A/B Replay"))
        winner = str(ab_result.get("winner", "tie"))
        v_col = "#34d399" if winner == "after" else ("#f87171" if winner == "before" else "#fbbf24")
        v_bg = "#0f2920" if winner == "after" else ("#281518" if winner == "before" else "#282011")
        self.lbl_verdict = QLabel(f"{obj_name} • {skill_name}  |  {verdict}")
        self.lbl_verdict.setStyleSheet(
            f"background-color: {v_bg}; border: 1px solid {v_col}; border-radius: 6px; "
            f"padding: 6px 10px; color: {v_col}; font-size: 13px; font-weight: 700;"
        )
        root.addWidget(self.lbl_verdict)

        panes = QHBoxLayout()
        panes.setSpacing(10)

        def _make_pane(tag: str, arm: Dict[str, object], accent: str) -> Tuple[QFrame, QLabel, QLabel]:
            card = QFrame()
            card.setStyleSheet(
                f"QFrame {{ background-color: #0d1117; border: 1px solid {accent}; border-radius: 8px; }}"
            )
            cl = QVBoxLayout(card)
            cl.setContentsMargins(8, 8, 8, 8)
            cl.setSpacing(6)
            passed = bool(arm.get("passed", False))
            p_txt = "PASS" if passed else "FAIL"
            p_clr = "#34d399" if passed else "#f87171"
            hdr = QLabel(
                f"{tag}: {arm.get('label', '--')}  •  "
                f"<span style='color:{p_clr};'>{p_txt}</span>  •  "
                f"Lift {float(arm.get('lift_cm', 0.0)):+.1f}cm  •  "
                f"Opp {float(arm.get('opp_deg', 0.0)):.0f}°"
            )
            hdr.setTextFormat(Qt.TextFormat.RichText)
            hdr.setStyleSheet("border: none; font-size: 12px; font-weight: 700; color: #f0f6fc;")
            cl.addWidget(hdr)

            img_lbl = QLabel("No frames")
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_lbl.setMinimumSize(460, 345)
            img_lbl.setStyleSheet("border: 1px solid #21262d; background-color: #070a0f; border-radius: 4px;")
            cl.addWidget(img_lbl, stretch=1)

            telem_lbl = QLabel("Phase: --")
            telem_lbl.setStyleSheet(
                "border: none; font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #8b949e;"
            )
            cl.addWidget(telem_lbl)
            return card, img_lbl, telem_lbl

        card_a, self.lbl_img_a, self.lbl_telem_a = _make_pane("System A (Before)", arm_a, "#d97706")
        card_b, self.lbl_img_b, self.lbl_telem_b = _make_pane("System B (After)", arm_b, "#059669")
        panes.addWidget(card_a, stretch=1)
        panes.addWidget(card_b, stretch=1)
        root.addLayout(panes, stretch=1)

        ctrl = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._on_play_toggled)
        ctrl.addWidget(self.btn_play)

        btn_prev = QPushButton("< Prev")
        btn_prev.clicked.connect(lambda: self._step(-1))
        ctrl.addWidget(btn_prev)

        btn_next = QPushButton("Next >")
        btn_next.clicked.connect(lambda: self._step(+1))
        ctrl.addWidget(btn_next)

        self.sl_frame = QSlider(Qt.Orientation.Horizontal)
        self.sl_frame.setRange(0, max(0, self._total - 1))
        self.sl_frame.valueChanged.connect(self._on_slider)
        ctrl.addWidget(self.sl_frame, stretch=1)

        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems([
            "0.05x", "0.10x", "0.15x", "0.20x", "0.25x",
            "0.30x", "0.35x", "0.40x", "0.45x", "0.50x",
            "0.75x", "1.0x", "2.0x",
        ])
        self.cmb_speed.setCurrentText("1.0x")
        self.cmb_speed.currentTextChanged.connect(self._update_timer_speed)
        ctrl.addWidget(self.cmb_speed)

        self.lbl_count = QLabel(f"0 / {self._total}")
        self.lbl_count.setObjectName("ValueBadge")
        ctrl.addWidget(self.lbl_count)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        ctrl.addWidget(btn_close)
        root.addLayout(ctrl)

        self._timer = QTimer(self)
        self._update_timer_speed(self.cmb_speed.currentText())
        self._timer.timeout.connect(self._on_tick)
        self._show_frame(0)

    def _update_timer_speed(self, txt: str) -> None:
        base_ms = 90
        try:
            mult = max(0.05, float(str(txt).strip().lower().rstrip("x")))
        except ValueError:
            mult = 1.0
        self._timer.setInterval(max(20, int(round(base_ms / mult))))

    @staticmethod
    def _format_telem_line(telem: Dict[str, object], idx: int, total: int) -> str:
        if not telem:
            return f"Frame {idx + 1}/{total}"
        ph = str(telem.get("phase", "--"))
        l_cm = float(telem.get("lift_cm", 0.0))
        d_cm = float(telem.get("disp_cm", 0.0))
        f_n = float(telem.get("total_force_N", 0.0))
        two_s = "YES" if telem.get("is_two_sided", False) else "NO"
        return f"[{idx + 1}/{total}] {ph} | Lift {l_cm:+.1f}cm | Disp {d_cm:.1f}cm | Force {f_n:.1f}N | 2S={two_s}"

    def _show_frame(self, idx: int) -> None:
        if self._total <= 0:
            return
        self._idx = max(0, min(int(idx), self._total - 1))
        if self._frames_a:
            ia = min(self._idx, len(self._frames_a) - 1)
            pa = _rgb_to_qpixmap(self._frames_a[ia], 480, 360)
            if pa is not None:
                self.lbl_img_a.setPixmap(pa)
            ta = self._telem_a[ia] if ia < len(self._telem_a) else {}
            self.lbl_telem_a.setText(self._format_telem_line(ta, ia, len(self._frames_a)))
        if self._frames_b:
            ib = min(self._idx, len(self._frames_b) - 1)
            pb = _rgb_to_qpixmap(self._frames_b[ib], 480, 360)
            if pb is not None:
                self.lbl_img_b.setPixmap(pb)
            tb = self._telem_b[ib] if ib < len(self._telem_b) else {}
            self.lbl_telem_b.setText(self._format_telem_line(tb, ib, len(self._frames_b)))
        self.sl_frame.blockSignals(True)
        self.sl_frame.setValue(self._idx)
        self.sl_frame.blockSignals(False)
        self.lbl_count.setText(f"{self._idx + 1} / {self._total}")

    def _step(self, delta: int) -> None:
        self.btn_play.setChecked(False)
        if self._total > 0:
            self._show_frame((self._idx + delta) % self._total)

    def _on_slider(self, val: int) -> None:
        self.btn_play.setChecked(False)
        self._show_frame(val)

    def _on_play_toggled(self, checked: bool) -> None:
        if checked and self._total > 1:
            if self._idx >= self._total - 1:
                self._show_frame(0)
            self.btn_play.setText("Pause")
            self._timer.start()
        else:
            self._timer.stop()
            self.btn_play.setText("Play")

    def _on_tick(self) -> None:
        if self._total <= 0 or self._idx >= self._total - 1:
            self.btn_play.setChecked(False)
            return
        self._show_frame(self._idx + 1)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)


EXEC_SPEED_CHOICES: List[str] = [
    "0.05x",
    "0.10x",
    "0.15x",
    "0.20x",
    "0.25x",
    "0.30x",
    "0.35x",
    "0.40x",
    "0.45x",
    "0.50x",
    "0.75x",
    "1x",
    "1.5x",
    "2x",
    "Max",
]


class PhysicsGraspDesktopWindow(QMainWindow):
    """Single-window integrated MuJoCo 3D Studio + interactive physics & manipulation console."""

    def __init__(
        self,
        studio: PhysicsGraspStudio,
        init_state: Dict[str, object],
        start_timers: bool = True,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.studio = studio
        self._worker: Optional[StudioActionWorker] = None
        self._active_threads: set = set()
        self._cancel_event: Optional[threading.Event] = None
        self._viewport_dirty = True
        self._pip_counter = 0
        self._syncing_table = False
        self._log_cursor = 0
        self._log_min_floor_seq = 0

        self.setWindowTitle("DexGraspVLA  •  Vector-Field Grabability & Manipulation Studio")
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            init_w = min(1480, max(1080, min(int(avail.width()), int(avail.width()) - 16)))
            init_h = min(900, max(620, min(int(avail.height()), int(avail.height()) - 32)))
        else:
            init_w, init_h = 1440, 880
        self.resize(init_w, init_h)
        self.setStyleSheet(STUDIO_QSS)

        self._playing_incremental = False
        self._exec_replay_pos_f: float = 0.0
        self._exec_replay_last_ts: float = 0.0
        self._start_timers = bool(start_timers)
        self._ab_last_result: Optional[Dict[str, object]] = None
        self._ab_benchmarks: Dict[str, object] = {}
        self._ab_ckpts: List[Dict[str, object]] = []
        self._last_brain_badge_key: Optional[Tuple[str, bool]] = None
        self._last_ab_scene_key: Optional[Tuple[str, float, float, float]] = None
        self._last_worker_busy: Optional[bool] = None
        self._last_pip_frames: Dict[int, np.ndarray] = {}
        self._saved_sidebar_w: int = 380
        self._saved_bottom_h: int = 128
        self._syncing_panes: bool = False
        self._webcam_worker = None
        self._snap_custom_q_hand: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._snap_active_digits: List[str] = ["TH", "FF", "MF"]
        self._snap_engagement_level: str = "3f_tripod"
        self._snap_source: str = "studio_slider"
        self._syncing_snap: bool = False
        self._snap_cam_counter: int = 0
        self._snap_current_q_arm: np.ndarray = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
        self._snap_keyframes: List[Dict[str, object]] = []
        self._snap_grasp_kf_idx: int = -1
        self._pending_snap_mode: Optional[str] = None
        self._clean_spawn_pose: Tuple[float, float, str, float, float, float] = (
            float(init_state.get("x", 0.23)),
            float(init_state.get("y", 0.0)),
            "Upright (0, 0, yaw)",
            float(init_state.get("roll_deg", 0.0)),
            float(init_state.get("pitch_deg", 0.0)),
            float(init_state.get("yaw_deg", 25.0)),
        )
        self._build_ui(init_state)
        self._wire_shortcuts()
        self._sync_object_fields(init_state, sync_sliders=True)
        self._record_clean_spawn_pose()
        self._sync_grabability_hud()
        self._rebuild_log_panel()
        self._sync_brain_badge()
        self._sync_ab_scene_info()
        self._sync_exec_replay_ui()
        self._sync_head_camera_ui()

        self._render_timer = QTimer(self)
        self._render_timer.setInterval(24)  # ~42 FPS smooth UI & live motion
        self._render_timer.timeout.connect(self._on_render_tick)
        self._snap_preview_timer = QTimer(self)
        self._snap_preview_timer.setSingleShot(True)
        self._snap_preview_timer.setInterval(30)
        self._snap_preview_timer.timeout.connect(lambda: self._flush_snap_preview(fast_preview=True))
        self._snap_metrics_timer = QTimer(self)
        self._snap_metrics_timer.setSingleShot(True)
        self._snap_metrics_timer.setInterval(180)
        self._snap_metrics_timer.timeout.connect(lambda: self._flush_snap_preview(fast_preview=False))
        self._traj_timer = QTimer(self)
        self._traj_timer.setInterval(90)
        self._traj_timer.timeout.connect(self._on_traj_play_tick)
        self._exec_replay_timer = QTimer(self)
        self._exec_replay_timer.setInterval(24)
        self._exec_replay_timer.timeout.connect(self._on_exec_replay_tick)
        if start_timers:
            self._render_timer.start()
            QTimer.singleShot(10, self._on_render_tick)
            self.studio.warm_warp_async()

    @staticmethod
    def _make_compact_combo(cmb: QComboBox, min_chars: int = 12) -> None:
        cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cmb.setMinimumContentsLength(int(min_chars))
        cmb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    @staticmethod
    def _compact_digits_str(raw: str) -> str:
        rep = (
            ("thumb", "TH"),
            ("index", "FF"),
            ("middle", "MF"),
            ("ring", "RF"),
            ("little", "LF"),
            ("palm", "PLM"),
        )
        out = str(raw)
        for k, v in rep:
            out = out.replace(k, v)
        return out

    def _set_status_text(self, text: str) -> None:
        s = str(text)
        self.lbl_status.setText(s)
        self.lbl_status.setToolTip(s)

    def _build_ui(self, init_state: Dict[str, object]) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        # ---- Top Header & Viewport Controls Bar (2 compact rows) ----
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_v = QVBoxLayout(header)
        header_v.setContentsMargins(10, 5, 10, 5)
        header_v.setSpacing(4)

        hdr_row1 = QHBoxLayout()
        hdr_row1.setContentsMargins(0, 0, 0, 0)
        hdr_row1.setSpacing(8)

        brand = QLabel("DexGraspVLA Studio")
        brand.setObjectName("BrandTitle")
        hdr_row1.addWidget(brand)

        self.lbl_target_pill = QLabel("Target: dumbbell")
        self.lbl_target_pill.setObjectName("TargetPill")
        self.lbl_target_pill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_target_pill.setMinimumWidth(120)
        self.lbl_target_pill.setMaximumWidth(320)
        hdr_row1.addWidget(self.lbl_target_pill, stretch=1)

        self.lbl_brain_pill = QLabel("Brain: --")
        self.lbl_brain_pill.setObjectName("TargetPill")
        hdr_row1.addWidget(self.lbl_brain_pill)

        hdr_row1.addStretch(1)

        self.btn_panels = QPushButton("Panels")
        self.btn_panels.setObjectName("SmallPresetBtn")
        self.btn_panels.setToolTip("Show/hide panes, sub-panels, or switch layout presets")
        self.panels_menu = QMenu(self)
        self.btn_panels.setMenu(self.panels_menu)
        hdr_row1.addWidget(self.btn_panels)

        lbl_spd = QLabel("Speed:")
        lbl_spd.setObjectName("MutedLabel")
        hdr_row1.addWidget(lbl_spd)
        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(EXEC_SPEED_CHOICES)
        self.cmb_speed.setCurrentText("1x")
        self.cmb_speed.setFixedWidth(74)
        hdr_row1.addWidget(self.cmb_speed)

        self.btn_live_phys = QPushButton("Live Physics")
        self.btn_live_phys.setCheckable(True)
        self.btn_live_phys.setObjectName("SmallPresetBtn")
        hdr_row1.addWidget(self.btn_live_phys)

        self.btn_replay_exec = QPushButton("Replay [P]")
        self.btn_replay_exec.setObjectName("PrimaryBtn")
        self.btn_replay_exec.setEnabled(False)
        self.btn_replay_exec.setToolTip("Replay last executed movement in 3D from reset state to final state (Shortcut: P)")
        self.btn_replay_exec.clicked.connect(self._on_replay_last_exec)
        hdr_row1.addWidget(self.btn_replay_exec)

        self.btn_reset_home = QPushButton("Reset Home [R]")
        self.btn_reset_home.clicked.connect(self._on_reset_home)
        hdr_row1.addWidget(self.btn_reset_home)

        self.btn_stop = QPushButton("Stop [Esc]")
        self.btn_stop.setObjectName("StopBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop_or_exit_preview)
        hdr_row1.addWidget(self.btn_stop)
        header_v.addLayout(hdr_row1)

        self.hdr_row2_widget = QWidget()
        hdr_row2 = QHBoxLayout(self.hdr_row2_widget)
        hdr_row2.setContentsMargins(0, 0, 0, 0)
        hdr_row2.setSpacing(6)

        # Camera presets
        for label, preset in [
            ("Iso [1]", "isometric"),
            ("Focus [F]", "focus"),
            ("Top [3]", "top"),
            ("Front [4]", "front"),
            ("Side [5]", "side"),
            ("Head [6]", "head"),
        ]:
            b = QPushButton(label)
            b.setObjectName("SmallPresetBtn")
            b.clicked.connect(lambda _chk=False, pr=preset: self._set_camera_preset(pr))
            hdr_row2.addWidget(b)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.VLine)
        sep1.setStyleSheet("color: #30363d;")
        hdr_row2.addWidget(sep1)

        # 3D MuJoCo Overlay Toggles
        self.btn_vis_contacts = self._make_toggle_btn("Contacts", self._on_vis_changed)
        self.btn_vis_forces = self._make_toggle_btn("Forces", self._on_vis_changed)
        self.btn_vis_com = self._make_toggle_btn("CoM", self._on_vis_changed)
        self.btn_vis_tactile = self._make_toggle_btn("Tactile", self._on_vis_changed)
        self.btn_vis_xray = self._make_toggle_btn("X-Ray", self._on_vis_changed)
        for b in (self.btn_vis_contacts, self.btn_vis_forces, self.btn_vis_com, self.btn_vis_tactile, self.btn_vis_xray):
            hdr_row2.addWidget(b)

        hdr_row2.addStretch(1)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.Shape.VLine)
        sep2.setStyleSheet("color: #30363d;")
        hdr_row2.addWidget(sep2)

        self.btn_q_sidebar = self._make_toggle_btn("Sidebar", lambda chk: (not self._syncing_panes) and self.set_pane_visible("sidebar", chk))
        self.btn_q_sidebar.setToolTip("Show/hide left control sidebar (Ctrl+B)")
        hdr_row2.addWidget(self.btn_q_sidebar)

        self.btn_q_cameras = self._make_toggle_btn("Cameras", self._on_quick_cameras_toggled)
        self.btn_q_cameras.setToolTip("Show/hide Wrist & Head Camera outputs at the bottom")
        hdr_row2.addWidget(self.btn_q_cameras)

        self.btn_q_telemetry = self._make_toggle_btn("Telemetry", self._on_quick_telemetry_toggled)
        self.btn_q_telemetry.setToolTip("Show/hide 5-Digit Force meters & Live Telemetry grid")
        hdr_row2.addWidget(self.btn_q_telemetry)

        header_v.addWidget(self.hdr_row2_widget)

        root.addWidget(header)

        # ---- Main Horizontal Splitter ----
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.splitterMoved.connect(self._on_any_splitter_moved)
        self.main_splitter = splitter
        root.addWidget(splitter, stretch=1)

        # ======== LEFT CONTROL SIDEBAR ========
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(336)
        scroll.setMaximumWidth(780)
        self.sidebar_scroll = scroll
        left_panel = QWidget()
        left_l = QVBoxLayout(left_panel)
        left_l.setContentsMargins(2, 0, 6, 4)
        left_l.setSpacing(6)

        # --- Card 1: Object, Pose & Physics Lab ---
        obj_box = QGroupBox("1. Object, Pose && Physics Lab")
        self.obj_box = obj_box
        obj_l = QVBoxLayout(obj_box)
        obj_l.setSpacing(4)

        self.cmb_asset_filter = QComboBox()
        self.cmb_asset_filter.addItems([
            "All",
            "Procedural",
            "USDCraft Rigid",
            "USDCraft Articulated",
            "USDCraft Soft/Cloth/Cable",
        ])
        self._make_compact_combo(self.cmb_asset_filter, min_chars=12)
        self.cmb_asset_filter.currentTextChanged.connect(lambda _t: self._refresh_shape_choices())
        row_filter = QHBoxLayout()
        row_filter.setSpacing(6)
        lbl_flt = QLabel("Asset Filter")
        lbl_flt.setObjectName("MutedLabel")
        row_filter.addWidget(lbl_flt)
        row_filter.addWidget(self.cmb_asset_filter, 1)
        obj_l.addLayout(row_filter)

        row_shape = QHBoxLayout()
        row_shape.setSpacing(6)
        self.cmb_shape = QComboBox()
        self._make_compact_combo(self.cmb_shape, min_chars=12)
        self._refresh_shape_choices()
        self.cmb_shape.setCurrentText("dumbbell")
        row_shape.addWidget(self.cmb_shape, stretch=3)

        lbl_seed = QLabel("Seed")
        lbl_seed.setObjectName("MutedLabel")
        row_shape.addWidget(lbl_seed)
        self.spn_seed = QSpinBox()
        self.spn_seed.setRange(0, 999999)
        self.spn_seed.setValue(42)
        self.spn_seed.setFixedWidth(74)
        row_shape.addWidget(self.spn_seed)

        lbl_cl = QLabel("Clutter")
        lbl_cl.setObjectName("MutedLabel")
        row_shape.addWidget(lbl_cl)
        self.spn_clutter = QSpinBox()
        self.spn_clutter.setRange(0, 3)
        self.spn_clutter.setValue(1)
        self.spn_clutter.setFixedWidth(48)
        row_shape.addWidget(self.spn_clutter)
        obj_l.addLayout(row_shape)

        row_phys_ovr = QHBoxLayout()
        self.chk_ovr_phys = QCheckBox("Override Mass / Friction")
        row_phys_ovr.addWidget(self.chk_ovr_phys)
        self.btn_rnd_all = QPushButton("Randomize Scene")
        self.btn_rnd_all.setToolTip("Randomize Object + 3D Pose")
        self.btn_rnd_all.setObjectName("SmallPresetBtn")
        self.btn_rnd_all.clicked.connect(self._on_randomize_all)
        row_phys_ovr.addWidget(self.btn_rnd_all)
        obj_l.addLayout(row_phys_ovr)

        self.sl_mass = SliderField("Mass (kg)", 0.03, 0.50, float(init_state["mass_kg"]), 0.01, "{:.2f}")
        self.sl_mu = SliderField("Friction (mu)", 0.15, 1.50, float(init_state["friction_mu"]), 0.02, "{:.2f}")
        self.sl_x = SliderField("Table X (m)", 0.05, 0.60, 0.23, 0.005, "{:.3f}")
        self.sl_y = SliderField("Table Y (m)", -0.55, 0.55, 0.00, 0.005, "{:.3f}")
        for s in (self.sl_mass, self.sl_mu, self.sl_x, self.sl_y):
            obj_l.addWidget(s)
        self.sl_x.valueChanged.connect(lambda _v: self._record_clean_spawn_pose())
        self.sl_y.valueChanged.connect(lambda _v: self._record_clean_spawn_pose())

        row_pose = QHBoxLayout()
        lbl_p = QLabel("3D Pose Preset")
        lbl_p.setFixedWidth(86)
        lbl_p.setStyleSheet("color: #c9d1d9;")
        row_pose.addWidget(lbl_p)
        self.cmb_pose = QComboBox()
        self._make_compact_combo(self.cmb_pose, min_chars=12)
        self.cmb_pose.addItems(POSE_PRESETS)
        self.cmb_pose.setCurrentText("Upright (0, 0, yaw)")
        self.cmb_pose.currentTextChanged.connect(lambda _s: self._record_clean_spawn_pose())
        row_pose.addWidget(self.cmb_pose, stretch=1)
        obj_l.addLayout(row_pose)

        self.sl_roll = SliderField("Roll (deg)", -180.0, 180.0, float(init_state["roll_deg"]), 5.0, "{:+.0f}")
        self.sl_pitch = SliderField("Pitch (deg)", -180.0, 180.0, float(init_state["pitch_deg"]), 5.0, "{:+.0f}")
        self.sl_yaw = SliderField("Yaw (deg)", -180.0, 180.0, float(init_state["yaw_deg"]), 5.0, "{:+.0f}")
        for s in (self.sl_roll, self.sl_pitch, self.sl_yaw):
            obj_l.addWidget(s)
            s.valueChanged.connect(lambda _v: self._record_clean_spawn_pose())

        row_spawn_btns = QHBoxLayout()
        self.btn_spawn = QPushButton("Spawn Scene")
        self.btn_spawn.setObjectName("PrimaryBtn")
        self.btn_spawn.clicked.connect(self._on_spawn_scene)
        row_spawn_btns.addWidget(self.btn_spawn, stretch=2)

        self.btn_apply_live = QPushButton("Apply Live")
        self.btn_apply_live.setToolTip("Apply Pose / Physics Live")
        self.btn_apply_live.clicked.connect(self._on_apply_live)
        row_spawn_btns.addWidget(self.btn_apply_live, stretch=2)
        obj_l.addLayout(row_spawn_btns)

        self.lbl_obj_summary = QLabel()
        self.lbl_obj_summary.setWordWrap(True)
        self.lbl_obj_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_obj_summary.setObjectName("MutedLabel")
        obj_l.addWidget(self.lbl_obj_summary)

        left_l.addWidget(obj_box)

        # --- Card 1b: Active Head Camera (3-DOF Gimbal) ---
        head_box = QGroupBox("Head Camera (720p 3-DOF Gimbal)")
        self.head_box = head_box
        head_l = QVBoxLayout(head_box)
        head_l.setSpacing(4)

        row_hd_top = QHBoxLayout()
        row_hd_top.setSpacing(4)
        self.chk_head_autotrack = QCheckBox("Auto-Track")
        self.chk_head_autotrack.setChecked(True)
        self.chk_head_autotrack.setToolTip("Auto-Track Hand: keeps hand centered (85%->100% blend) with full arm & object framing")
        self.chk_head_autotrack.toggled.connect(self._on_head_autotrack_toggled)
        row_hd_top.addWidget(self.chk_head_autotrack)

        self.btn_head_center = QPushButton("Center")
        self.btn_head_center.setObjectName("SmallPresetBtn")
        self.btn_head_center.setToolTip("Center Head Camera on Hand")
        self.btn_head_center.clicked.connect(self._on_head_center)
        row_hd_top.addWidget(self.btn_head_center)

        self.btn_head_neutral = QPushButton("Neutral")
        self.btn_head_neutral.setObjectName("SmallPresetBtn")
        self.btn_head_neutral.clicked.connect(self._on_head_neutral)
        row_hd_top.addWidget(self.btn_head_neutral)

        self.lbl_head_framing = QLabel("Arm: --%")
        self.lbl_head_framing.setObjectName("MutedLabel")
        row_hd_top.addWidget(self.lbl_head_framing, stretch=1)
        head_l.addLayout(row_hd_top)

        self.sl_head_pan = SliderField("Pan Z (deg)", -85.0, 85.0, 0.0, 1.0, "{:+.0f}°")
        self.sl_head_tilt = SliderField("Tilt Y (deg)", -55.0, 20.0, 0.0, 1.0, "{:+.0f}°")
        self.sl_head_roll = SliderField("Roll X (deg)", -15.0, 15.0, 0.0, 1.0, "{:+.0f}°")
        self.sl_head_pan.valueChanged.connect(lambda _v: self._on_head_gimbal_slider_changed(from_roll=False))
        self.sl_head_tilt.valueChanged.connect(lambda _v: self._on_head_gimbal_slider_changed(from_roll=False))
        self.sl_head_roll.valueChanged.connect(lambda _v: self._on_head_gimbal_slider_changed(from_roll=True))
        for sh_sl in (self.sl_head_pan, self.sl_head_tilt, self.sl_head_roll):
            head_l.addWidget(sh_sl)

        left_l.addWidget(head_box)

        # --- Card 2: Interactive Manipulation Tabs ---
        self.tabs = QTabWidget()
        self.tabs.tabBar().setUsesScrollButtons(True)
        self.tabs.tabBar().setExpanding(False)

        # Tab 1: Pick & Grasp Topologies (Vector-Field Grabability + Micro-Sim)
        tab_pick = QWidget()
        tp_l = QVBoxLayout(tab_pick)
        tp_l.setContentsMargins(4, 6, 4, 4)
        tp_l.setSpacing(5)

        row_eng = QHBoxLayout()
        row_eng.setSpacing(4)
        lbl_eng = QLabel("Engine")
        lbl_eng.setStyleSheet("color: #7dd3fc; font-weight: 600;")
        row_eng.addWidget(lbl_eng)
        self.cmb_engine = QComboBox()
        self._make_compact_combo(self.cmb_engine, min_chars=7)
        self.cmb_engine.addItems(GRASP_ENGINE_CHOICES)
        self.cmb_engine.setCurrentText("vector_field")
        self.cmb_engine.currentTextChanged.connect(self._on_vf_option_changed)
        row_eng.addWidget(self.cmb_engine, stretch=2)
        self.chk_verify_sim = QCheckBox("Micro-Sim")
        self.chk_verify_sim.setChecked(True)
        row_eng.addWidget(self.chk_verify_sim)
        self.spn_topk = QSpinBox()
        self.spn_topk.setRange(1, 8)
        self.spn_topk.setValue(5)
        self.spn_topk.setPrefix("K=")
        self.spn_topk.setFixedWidth(52)
        row_eng.addWidget(self.spn_topk)
        tp_l.addLayout(row_eng)

        # Open3D-parity Vector-Field Grabability controls
        self.vf_lab_frame = QFrame()
        self.vf_lab_frame.setObjectName("ToolbarCard")
        vf_l = QVBoxLayout(self.vf_lab_frame)
        vf_l.setContentsMargins(6, 5, 6, 5)
        vf_l.setSpacing(3)

        row_vf_top = QHBoxLayout()
        row_vf_top.setSpacing(4)
        lbl_vff = QLabel("Field")
        lbl_vff.setObjectName("MutedLabel")
        row_vf_top.addWidget(lbl_vff)
        self.cmb_vf_field = QComboBox()
        self._make_compact_combo(self.cmb_vf_field, min_chars=7)
        self.cmb_vf_field.addItems(VF_FIELD_TYPE_CHOICES)
        self.cmb_vf_field.setCurrentText("table_pinch")
        self.cmb_vf_field.currentTextChanged.connect(self._on_vf_option_changed)
        row_vf_top.addWidget(self.cmb_vf_field, stretch=2)

        lbl_vfs = QLabel("Algo")
        lbl_vfs.setObjectName("MutedLabel")
        row_vf_top.addWidget(lbl_vfs)
        self.cmb_vf_solver = QComboBox()
        self._make_compact_combo(self.cmb_vf_solver, min_chars=7)
        self.cmb_vf_solver.addItems(VF_SOLVER_CHOICES)
        self.cmb_vf_solver.setCurrentText("multi_seed_rank")
        self.cmb_vf_solver.currentTextChanged.connect(self._on_vf_option_changed)
        row_vf_top.addWidget(self.cmb_vf_solver, stretch=2)
        vf_l.addLayout(row_vf_top)

        row_vf_prs = QHBoxLayout()
        lbl_vfp = QLabel("VF Fingers")
        lbl_vfp.setFixedWidth(72)
        lbl_vfp.setStyleSheet("color: #c9d1d9;")
        row_vf_prs.addWidget(lbl_vfp)
        self.cmb_vf_preset = QComboBox()
        self._make_compact_combo(self.cmb_vf_preset, min_chars=7)
        self.cmb_vf_preset.addItems(VF_PRESET_CHOICES)
        self.cmb_vf_preset.setCurrentText("auto")
        self.cmb_vf_preset.currentTextChanged.connect(self._on_vf_option_changed)
        row_vf_prs.addWidget(self.cmb_vf_preset, stretch=1)
        vf_l.addLayout(row_vf_prs)

        self.sl_vf_lambda = SliderField("Field Range", 0.010, 0.050, 0.025, 0.002, "{:.3f}")
        self.sl_vf_oppose = SliderField("Oppose Weight", 0.50, 10.00, 5.00, 0.25, "{:.2f}")
        self.sl_vf_loop = SliderField("Loop Wrap Wt", 0.00, 6.00, 2.80, 0.20, "{:.2f}")
        self.sl_obj_opacity = SliderField("Obj Opacity", 0.15, 1.00, 1.00, 0.05, "{:.2f}")
        for s_vf in (self.sl_vf_lambda, self.sl_vf_oppose, self.sl_vf_loop):
            s_vf.valueChanged.connect(self._on_vf_option_changed)
            vf_l.addWidget(s_vf)
        self.sl_obj_opacity.valueChanged.connect(self._on_obj_opacity_changed)
        vf_l.addWidget(self.sl_obj_opacity)
        tp_l.addWidget(self.vf_lab_frame)

        row_filt = QHBoxLayout()
        row_filt.setSpacing(4)
        lbl_tf = QLabel("Filter")
        lbl_tf.setStyleSheet("color: #c9d1d9;")
        row_filt.addWidget(lbl_tf)
        self.cmb_topo = QComboBox()
        self._make_compact_combo(self.cmb_topo, min_chars=7)
        self.cmb_topo.addItems(TOPOLOGY_CHOICES)
        self.cmb_topo.setCurrentText("auto")
        row_filt.addWidget(self.cmb_topo, stretch=1)
        lbl_gs = QLabel("Style")
        lbl_gs.setStyleSheet("color: #c9d1d9;")
        row_filt.addWidget(lbl_gs)
        self.cmb_grip_style = QComboBox()
        self._make_compact_combo(self.cmb_grip_style, min_chars=7)
        self.cmb_grip_style.addItems(GRIP_STYLE_CHOICES)
        self.cmb_grip_style.setCurrentText("auto")
        row_filt.addWidget(self.cmb_grip_style, stretch=1)
        tp_l.addLayout(row_filt)

        row_unused = QHBoxLayout()
        row_unused.setSpacing(4)
        lbl_up = QLabel("Unused")
        lbl_up.setStyleSheet("color: #c9d1d9;")
        row_unused.addWidget(lbl_up)
        self.cmb_unused_posture = QComboBox()
        self._make_compact_combo(self.cmb_unused_posture, min_chars=7)
        self.cmb_unused_posture.addItems(UNUSED_POSTURE_CHOICES)
        self.cmb_unused_posture.setCurrentText("relaxed_extended")
        row_unused.addWidget(self.cmb_unused_posture, stretch=1)
        self.chk_auto_retry = QCheckBox("Auto-Retry")
        self.chk_auto_retry.setChecked(True)
        self.chk_auto_retry.setToolTip(
            "Automatically detects the object's true live 6-DoF pose on drift or slip and replans cleanly"
        )
        row_unused.addWidget(self.chk_auto_retry)
        tp_l.addLayout(row_unused)

        row_seed = QHBoxLayout()
        row_seed.setSpacing(4)
        lbl_sd = QLabel("Seed")
        lbl_sd.setStyleSheet("color: #c9d1d9;")
        row_seed.addWidget(lbl_sd)
        self.spn_grasp_seed = QSpinBox()
        self.spn_grasp_seed.setRange(0, 999999)
        self.spn_grasp_seed.setValue(0)
        self.spn_grasp_seed.setFixedWidth(62)
        row_seed.addWidget(self.spn_grasp_seed)
        self.btn_seed_next = QPushButton("+1 Seed")
        self.btn_seed_next.setMinimumWidth(70)
        self.btn_seed_next.clicked.connect(self._on_next_grasp_seed)
        row_seed.addWidget(self.btn_seed_next)
        self.btn_auto_inc_seed = QPushButton("Auto +1")
        self.btn_auto_inc_seed.setCheckable(True)
        self.btn_auto_inc_seed.setChecked(False)
        self.btn_auto_inc_seed.setToolTip(
            "When ON, Grasp Seed increments automatically by +1 on both Analyze and Execute runs (OFF by default)"
        )
        row_seed.addWidget(self.btn_auto_inc_seed, stretch=1)
        tp_l.addLayout(row_seed)

        row_grip = QHBoxLayout()
        self.chk_grip_ovr = QCheckBox("Grip Force Override")
        row_grip.addWidget(self.chk_grip_ovr)
        self.sl_grip_scale = SliderField("Scale", 0.10, 1.00, 0.72, 0.02, "{:.2f}")
        self.sl_grip_scale.lbl.setFixedWidth(40)
        row_grip.addWidget(self.sl_grip_scale, stretch=1)
        tp_l.addLayout(row_grip)

        row_ckpt = QHBoxLayout()
        lbl_ckpt = QLabel("Brain Checkpoint")
        lbl_ckpt.setObjectName("MutedLabel")
        row_ckpt.addWidget(lbl_ckpt)
        self.cmb_brain_ckpt = QComboBox()
        self._make_compact_combo(self.cmb_brain_ckpt, min_chars=12)
        self._ab_ckpts = discover_neural_checkpoints()
        for entry in self._ab_ckpts:
            self.cmb_brain_ckpt.addItem(str(entry["label"]), entry)
        self.cmb_brain_ckpt.currentIndexChanged.connect(self._on_brain_ckpt_changed)
        row_ckpt.addWidget(self.cmb_brain_ckpt, stretch=1)
        tp_l.addLayout(row_ckpt)

        row_reflex = QHBoxLayout()
        row_reflex.setSpacing(4)
        self.chk_neural_reflex = QCheckBox("Neural Reflex (EGGROLL)")
        self.chk_neural_reflex.setChecked(bool(getattr(self.studio, "neural_reflex_enabled", False)))
        self.chk_neural_reflex.toggled.connect(self._on_neural_reflex_toggled)
        self.chk_neural_reflex.toggled.connect(lambda _v: QTimer.singleShot(0, self._sync_brain_badge))
        row_reflex.addWidget(self.chk_neural_reflex)
        row_reflex.addStretch(1)

        self.btn_reload_brain = QPushButton("Reload")
        self.btn_reload_brain.setObjectName("SmallPresetBtn")
        self.btn_reload_brain.setToolTip("Reload EGGROLL Neural Reflex checkpoint")
        self.btn_reload_brain.clicked.connect(self._on_reload_brain)
        self.btn_reload_brain.clicked.connect(lambda: QTimer.singleShot(0, self._sync_brain_badge))
        row_reflex.addWidget(self.btn_reload_brain)
        tp_l.addLayout(row_reflex)

        row_hardcase = QHBoxLayout()
        self.chk_auto_hardcase = QCheckBox("Auto-Log Hard Cases")
        self.chk_auto_hardcase.setChecked(bool(getattr(self.studio, "auto_log_hard_cases", True)))
        self.chk_auto_hardcase.toggled.connect(self._on_auto_hardcase_toggled)
        row_hardcase.addWidget(self.chk_auto_hardcase)
        row_hardcase.addStretch(1)
        tp_l.addLayout(row_hardcase)

        self.btn_analyze = QPushButton("Analyze && Rank Grasps")
        self.btn_analyze.setToolTip("Vector-Field Grabability + Micro-Sim Verification")
        self.btn_analyze.setObjectName("PrimaryBtn")
        self.btn_analyze.clicked.connect(self._on_analyze_grasps)
        tp_l.addWidget(self.btn_analyze)

        self.tbl_cands = QTableWidget(0, 9)
        self.tbl_cands.setHorizontalHeaderLabels(["#", "Style", "Fingers", "Part", "Wrap°", "Q1", "CamClr", "Sim", "Score"])
        self.tbl_cands.setAlternatingRowColors(True)
        self.tbl_cands.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_cands.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tbl_cands.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_cands.verticalHeader().setVisible(False)
        self.tbl_cands.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_cands.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_cands.setMinimumHeight(155)
        self.tbl_cands.itemSelectionChanged.connect(self._on_cand_row_selected)
        tp_l.addWidget(self.tbl_cands, stretch=1)

        # Open3D Closing-Trajectory Frame Stepper & Virtual Lift Controls
        row_traj = QHBoxLayout()
        row_traj.setSpacing(4)
        self.btn_step_prev = QPushButton("<")
        self.btn_step_prev.setObjectName("SmallPresetBtn")
        self.btn_step_prev.setToolTip("Previous Closing Frame")
        self.btn_step_prev.setFixedWidth(28)
        self.btn_step_prev.clicked.connect(self._on_step_prev)
        row_traj.addWidget(self.btn_step_prev)

        self.btn_play_traj = QPushButton("Play")
        self.btn_play_traj.setCheckable(True)
        self.btn_play_traj.setObjectName("SmallPresetBtn")
        self.btn_play_traj.toggled.connect(self._on_toggle_play_traj)
        row_traj.addWidget(self.btn_play_traj)

        self.btn_step_next = QPushButton(">")
        self.btn_step_next.setObjectName("SmallPresetBtn")
        self.btn_step_next.setToolTip("Next Closing Frame")
        self.btn_step_next.setFixedWidth(28)
        self.btn_step_next.clicked.connect(self._on_step_next)
        row_traj.addWidget(self.btn_step_next)

        self.sl_traj_frame = QSlider(Qt.Orientation.Horizontal)
        self.sl_traj_frame.setRange(0, 0)
        self.sl_traj_frame.setMinimumWidth(40)
        self.sl_traj_frame.valueChanged.connect(self._on_traj_slider_changed)
        row_traj.addWidget(self.sl_traj_frame, stretch=1)

        self.lbl_traj_frame = QLabel("0/0")
        self.lbl_traj_frame.setObjectName("ValueBadge")
        self.lbl_traj_frame.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row_traj.addWidget(self.lbl_traj_frame)

        self.btn_virt_lift = QPushButton("Virt Lift")
        self.btn_virt_lift.setObjectName("SmallPresetBtn")
        self.btn_virt_lift.setToolTip("Run 6-way gravity + shake LP stability test on current pose")
        self.btn_virt_lift.clicked.connect(self._on_run_virtual_lift)
        row_traj.addWidget(self.btn_virt_lift)
        tp_l.addLayout(row_traj)

        row_pick_act = QHBoxLayout()
        row_pick_act.setSpacing(4)
        self.btn_preview_cand = QPushButton("Preview")
        self.btn_preview_cand.setToolTip("Preview 3D grasp pose")
        self.btn_preview_cand.clicked.connect(self._on_preview_selected_cand)
        row_pick_act.addWidget(self.btn_preview_cand)

        self.btn_exit_preview = QPushButton("Live")
        self.btn_exit_preview.setToolTip("Return to Live Simulation")
        self.btn_exit_preview.clicked.connect(self._on_exit_preview)
        row_pick_act.addWidget(self.btn_exit_preview)

        self.btn_exec_pick = QPushButton("Execute Pick && Lift")
        self.btn_exec_pick.setObjectName("ExecBtn")
        self.btn_exec_pick.clicked.connect(lambda: self._on_execute_pick(also_place=False))
        row_pick_act.addWidget(self.btn_exec_pick, stretch=2)
        tp_l.addLayout(row_pick_act)

        self.tabs.addTab(tab_pick, "Pick")

        # Tab 2: Gentle Placement
        tab_place = QWidget()
        tpl_l = QVBoxLayout(tab_place)
        tpl_l.setContentsMargins(4, 6, 4, 4)
        tpl_l.setSpacing(6)

        self.cmb_place_preset = QComboBox()
        self._make_compact_combo(self.cmb_place_preset, min_chars=10)
        self.cmb_place_preset.addItems(list(PLACE_PRESETS.keys()))
        self.cmb_place_preset.currentTextChanged.connect(self._on_place_preset_changed)
        tpl_l.addWidget(self.cmb_place_preset)

        self.sl_px = SliderField("Target X (m)", -0.20, 0.30, -0.125, 0.005, "{:.3f}")
        self.sl_py = SliderField("Target Y (m)", -0.22, 0.22, 0.000, 0.005, "{:.3f}")
        self.sl_pz = SliderField("Surface Z (m)", -0.07, 0.15, -0.050, 0.005, "{:.3f}")
        self.sl_pclr = SliderField("Clearance (m)", 0.05, 0.18, 0.11, 0.01, "{:.2f}")
        for s in (self.sl_px, self.sl_py, self.sl_pz, self.sl_pclr):
            tpl_l.addWidget(s)

        row_place_act = QHBoxLayout()
        row_place_act.setSpacing(4)
        self.btn_pick_place = QPushButton("Pick && Place")
        self.btn_pick_place.setToolTip("Pick Selected & Place")
        self.btn_pick_place.setObjectName("ExecBtn")
        self.btn_pick_place.clicked.connect(lambda: self._on_execute_pick(also_place=True))
        row_place_act.addWidget(self.btn_pick_place)

        self.btn_place_held = QPushButton("Place Held")
        self.btn_place_held.setToolTip("Place Held Object")
        self.btn_place_held.clicked.connect(self._on_execute_place_held)
        row_place_act.addWidget(self.btn_place_held)
        tpl_l.addLayout(row_place_act)
        tpl_l.addStretch(1)

        self.tabs.addTab(tab_place, "Place")

        # Tab 3: Anti-Tip Straight Push
        tab_push = QWidget()
        tpu_l = QVBoxLayout(tab_push)
        tpu_l.setContentsMargins(4, 6, 4, 4)
        tpu_l.setSpacing(6)

        row_qdir = QHBoxLayout()
        row_qdir.setSpacing(4)
        for text, tip, ang in [("+Y", "+Y (90°)", 90.0), ("-Y", "-Y (-90°)", -90.0), ("+X", "+X (0°)", 0.0), ("-X", "-X (180°)", 180.0)]:
            bq = QPushButton(text)
            bq.setObjectName("SmallPresetBtn")
            bq.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            bq.setMinimumWidth(44)
            bq.setToolTip(tip)
            bq.clicked.connect(lambda _chk=False, a=ang: self.sl_push_ang.set_value(a, emit=False))
            row_qdir.addWidget(bq)
        tpu_l.addLayout(row_qdir)

        self.sl_push_ang = SliderField("Direction (deg)", -180.0, 180.0, 90.0, 5.0, "{:+.0f}")
        self.sl_push_dist = SliderField("Distance (m)", 0.04, 0.16, 0.10, 0.01, "{:.2f}")
        tpu_l.addWidget(self.sl_push_ang)
        tpu_l.addWidget(self.sl_push_dist)

        row_post = QGridLayout()
        row_post.setHorizontalSpacing(6)
        row_post.setVerticalSpacing(2)
        lbl_pst = QLabel("Mode:")
        lbl_pst.setStyleSheet("color: #c9d1d9;")
        row_post.addWidget(lbl_pst, 0, 0)
        self.push_posture_grp = QButtonGroup(self)
        mode_radios = {}
        for mode in ("auto", "flat_ridge", "cupped_cradle"):
            rb = QRadioButton(mode)
            if mode == "auto":
                rb.setChecked(True)
            self.push_posture_grp.addButton(rb)
            mode_radios[mode] = rb
        row_post.addWidget(mode_radios["auto"], 0, 1)
        row_post.addWidget(mode_radios["flat_ridge"], 0, 2)
        row_post.addWidget(mode_radios["cupped_cradle"], 1, 1, 1, 2)
        row_post.setColumnStretch(3, 1)
        tpu_l.addLayout(row_post)

        row_push_act = QHBoxLayout()
        row_push_act.setSpacing(4)
        self.btn_preview_push = QPushButton("Preview Push")
        self.btn_preview_push.clicked.connect(self._on_preview_push)
        row_push_act.addWidget(self.btn_preview_push)

        self.btn_exec_push = QPushButton("Execute Push")
        self.btn_exec_push.setToolTip("Execute Anti-Tip Push")
        self.btn_exec_push.setObjectName("ExecBtn")
        self.btn_exec_push.clicked.connect(self._on_execute_push)
        row_push_act.addWidget(self.btn_exec_push, stretch=2)
        tpu_l.addLayout(row_push_act)
        tpu_l.addStretch(1)

        self.tabs.addTab(tab_push, "Push")

        # Tab 4: Human Skeleton Hand Grasp Snapshot Studio + DemoGen Multiplier
        tab_snap = QWidget()
        self._build_snap_tab(tab_snap)
        self._snap_tab_idx = self.tabs.addTab(tab_snap, "Snap")

        # Tab 5: Before vs After Evolution Showcase & Live 3D A/B Comparator
        tab_ab = QWidget()
        self._build_ab_tab(tab_ab)
        self._ab_tab_idx = self.tabs.addTab(tab_ab, "A/B")

        # Tab 5: Live Verbose Diagnostics & Anomaly Logs
        tab_logs = QWidget()
        tlg_l = QVBoxLayout(tab_logs)
        tlg_l.setContentsMargins(4, 6, 4, 4)
        tlg_l.setSpacing(5)

        row_lg_hdr = QHBoxLayout()
        row_lg_hdr.setSpacing(4)
        lbl_flt = QLabel("Filter:")
        lbl_flt.setObjectName("MutedLabel")
        row_lg_hdr.addWidget(lbl_flt)

        self.cmb_log_filter = QComboBox()
        self._make_compact_combo(self.cmb_log_filter, min_chars=7)
        self.cmb_log_filter.addItems(["ALL", "INFO+", "WARN+", "ANOMALY+"])
        self.cmb_log_filter.setCurrentText("ALL")
        self.cmb_log_filter.currentTextChanged.connect(lambda _t: self._rebuild_log_panel())
        row_lg_hdr.addWidget(self.cmb_log_filter, stretch=1)

        self.btn_clear_logs = QPushButton("Clear")
        self.btn_clear_logs.setObjectName("SmallPresetBtn")
        self.btn_clear_logs.setToolTip("Clear Log View")
        self.btn_clear_logs.clicked.connect(self._on_clear_log_view)
        row_lg_hdr.addWidget(self.btn_clear_logs)

        self.btn_copy_log_path = QPushButton("Copy Path")
        self.btn_copy_log_path.setObjectName("SmallPresetBtn")
        self.btn_copy_log_path.clicked.connect(self._on_copy_log_path)
        row_lg_hdr.addWidget(self.btn_copy_log_path)
        tlg_l.addLayout(row_lg_hdr)

        self.lbl_log_counts = QLabel("Warn: 0 | Err: 0 | Anom: 0")
        self.lbl_log_counts.setObjectName("ValueBadge")
        self.lbl_log_counts.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tlg_l.addWidget(self.lbl_log_counts)

        self.lbl_log_file = QLabel("Log file: --")
        self.lbl_log_file.setObjectName("MutedLabel")
        self.lbl_log_file.setWordWrap(True)
        self.lbl_log_file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tlg_l.addWidget(self.lbl_log_file)

        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        self.txt_logs.setMaximumBlockCount(800)
        self.txt_logs.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.txt_logs.setStyleSheet(
            "QPlainTextEdit { background-color: #090d13; border: 1px solid #30363d; border-radius: 6px; "
            "font-family: 'JetBrains Mono', 'Consolas', monospace; font-size: 11px; color: #c9d1d9; padding: 4px; }"
        )
        tlg_l.addWidget(self.txt_logs, stretch=1)

        self._logs_tab_idx = self.tabs.addTab(tab_logs, "Logs")

        left_l.addWidget(self.tabs, stretch=1)
        scroll.setWidget(left_panel)
        splitter.addWidget(scroll)

        # ======== RIGHT STAGE: VERTICAL SPLITTER (VF BAR + 3D VIEWPORT | BOTTOM DOCK) ========
        right_panel = QWidget()
        right_l = QVBoxLayout(right_panel)
        right_l.setContentsMargins(4, 0, 0, 0)
        right_l.setSpacing(0)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.setChildrenCollapsible(False)
        self.right_splitter.splitterMoved.connect(self._on_any_splitter_moved)

        self.stage_top = QWidget()
        stage_top_l = QVBoxLayout(self.stage_top)
        stage_top_l.setContentsMargins(0, 0, 0, 0)
        stage_top_l.setSpacing(6)

        vf_bar = QFrame()
        self.vf_bar = vf_bar
        vf_bar.setObjectName("ToolbarCard")
        vf_bar.setFixedHeight(34)
        vfb_l = QHBoxLayout(vf_bar)
        vfb_l.setContentsMargins(8, 3, 8, 3)
        vfb_l.setSpacing(5)

        lbl_vf_3d = QLabel("VF 3D:")
        lbl_vf_3d.setObjectName("MutedLabel")
        vfb_l.addWidget(lbl_vf_3d)

        self.btn_vf_obj = self._make_toggle_btn("Obj Field", self._on_vf_vis_changed)
        self.btn_vf_shell = self._make_toggle_btn("3D Shell", self._on_vf_vis_changed)
        self.btn_vf_hand = self._make_toggle_btn("Hand Field", self._on_vf_vis_changed)
        self.btn_vf_halo = self._make_toggle_btn("Force/Halo", self._on_vf_vis_changed)
        self.btn_vf_skel = self._make_toggle_btn("Skeleton", self._on_vf_vis_changed)
        self.btn_vf_col = self._make_toggle_btn("ColSph", self._on_vf_vis_changed)
        self.btn_vf_obj.setChecked(True)
        self.btn_vf_hand.setChecked(True)
        self.btn_vf_halo.setChecked(True)
        for b_vf in (self.btn_vf_obj, self.btn_vf_shell, self.btn_vf_hand, self.btn_vf_halo, self.btn_vf_skel, self.btn_vf_col):
            vfb_l.addWidget(b_vf)

        self.lbl_vf_verdict = QLabel("VF Ready — Run Analyze or Next >")
        self.lbl_vf_verdict.setObjectName("TargetPill")
        self.lbl_vf_verdict.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_vf_verdict.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_vf_verdict.setMinimumWidth(140)
        self.lbl_vf_verdict.setMaximumWidth(440)
        vfb_l.addWidget(self.lbl_vf_verdict, stretch=1)
        stage_top_l.addWidget(vf_bar)

        self.viewport = MuJoCoViewportWidget(self.studio)
        self.viewport.setMinimumHeight(200)
        self.viewport.cameraChanged.connect(lambda: setattr(self, "_viewport_dirty", True))
        stage_top_l.addWidget(self.viewport, stretch=1)

        # Execution Replay Transport Bar (visible after any executed movement)
        self.replay_bar = QFrame()
        self.replay_bar.setObjectName("ToolbarCard")
        self.replay_bar.setFixedHeight(34)
        self.replay_bar.setVisible(False)
        rb_l = QHBoxLayout(self.replay_bar)
        rb_l.setContentsMargins(8, 3, 8, 3)
        rb_l.setSpacing(6)

        lbl_rp = QLabel("REPLAY:")
        lbl_rp.setObjectName("MutedLabel")
        rb_l.addWidget(lbl_rp)

        self.btn_replay_play = QPushButton("Play")
        self.btn_replay_play.setCheckable(True)
        self.btn_replay_play.setObjectName("SmallPresetBtn")
        self.btn_replay_play.toggled.connect(self._on_toggle_exec_replay_play)
        rb_l.addWidget(self.btn_replay_play)

        self.btn_replay_restart = QPushButton("|< Start")
        self.btn_replay_restart.setObjectName("SmallPresetBtn")
        self.btn_replay_restart.clicked.connect(self._on_replay_restart)
        rb_l.addWidget(self.btn_replay_restart)

        self.btn_replay_prev = QPushButton("<")
        self.btn_replay_prev.setObjectName("SmallPresetBtn")
        self.btn_replay_prev.setFixedWidth(28)
        self.btn_replay_prev.clicked.connect(lambda: self._step_exec_replay(-1))
        rb_l.addWidget(self.btn_replay_prev)

        self.btn_replay_next = QPushButton(">")
        self.btn_replay_next.setObjectName("SmallPresetBtn")
        self.btn_replay_next.setFixedWidth(28)
        self.btn_replay_next.clicked.connect(lambda: self._step_exec_replay(+1))
        rb_l.addWidget(self.btn_replay_next)

        self.sl_replay_frame = QSlider(Qt.Orientation.Horizontal)
        self.sl_replay_frame.setRange(0, 0)
        self.sl_replay_frame.valueChanged.connect(self._on_replay_slider_changed)
        rb_l.addWidget(self.sl_replay_frame, stretch=1)

        self.lbl_replay_info = QLabel("0 / 0")
        self.lbl_replay_info.setObjectName("ValueBadge")
        self.lbl_replay_info.setFixedWidth(86)
        rb_l.addWidget(self.lbl_replay_info)

        self.btn_replay_exit = QPushButton("Exit Replay")
        self.btn_replay_exit.setObjectName("SmallPresetBtn")
        self.btn_replay_exit.clicked.connect(lambda: self._stop_exec_replay(exit_mode=True))
        rb_l.addWidget(self.btn_replay_exit)
        stage_top_l.addWidget(self.replay_bar)
        self.right_splitter.addWidget(self.stage_top)

        # Bottom PiP & Tactile Telemetry Strip (Resizable + Hideable Sub-Panes)
        telem_frame = QFrame()
        self.telem_frame = telem_frame
        telem_frame.setObjectName("TelemetryStrip")
        telem_frame.setMinimumHeight(96)
        telem_frame.setMaximumHeight(460)
        tf_l = QHBoxLayout(telem_frame)
        tf_l.setContentsMargins(6, 4, 6, 4)
        tf_l.setSpacing(0)

        self.bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.bottom_splitter.setChildrenCollapsible(False)
        self.bottom_splitter.splitterMoved.connect(self._on_any_splitter_moved)

        # Wrist & Head Camera PiP thumbnails (scalable with pane size)
        self.lbl_wrist_pip = self._make_pip_label("Wrist Cam (640x480)", 120, 90, resizable=True, min_w=108, min_h=72)
        self.lbl_head_pip = self._make_pip_label("Head Cam (1280x720 16:9 HD)", 160, 90, resizable=True, min_w=144, min_h=72)
        self.pane_wrist_cam = self._wrap_pip("WRIST CAMERA", self.lbl_wrist_pip)
        self.pane_wrist_cam.setMinimumWidth(112)
        self.pane_head_cam = self._wrap_pip("HEAD CAMERA (16:9 HD)", self.lbl_head_pip)
        self.pane_head_cam.setMinimumWidth(148)
        self.bottom_splitter.addWidget(self.pane_wrist_cam)
        self.bottom_splitter.addWidget(self.pane_head_cam)

        # 5-Digit Tactile Force Meters
        digit_card = QWidget()
        self.pane_digit_forces = digit_card
        digit_card.setMinimumWidth(95)
        dc_l = QGridLayout(digit_card)
        dc_l.setContentsMargins(4, 2, 4, 2)
        dc_l.setHorizontalSpacing(4)
        dc_l.setVerticalSpacing(2)
        hdr_dig = QLabel("5-DIGIT FORCE (N)")
        hdr_dig.setToolTip("5-Digit Tactile Force (N)")
        hdr_dig.setObjectName("MutedLabel")
        hdr_dig.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        dc_l.addWidget(hdr_dig, 0, 0, 1, 2)

        self._digit_bars: List[QProgressBar] = []
        for row_i, dname in enumerate(["TH", "FF", "MF", "RF", "LF"], start=1):
            dl = QLabel(dname)
            dl.setFixedWidth(20)
            dl.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 11px;")
            bar = QProgressBar()
            bar.setMinimumWidth(42)
            bar.setRange(0, 300)  # tenths of Newton (0 .. 30.0 N)
            bar.setValue(0)
            bar.setFormat("0.0 N")
            dc_l.addWidget(dl, row_i, 0)
            dc_l.addWidget(bar, row_i, 1)
            self._digit_bars.append(bar)
        dc_l.setRowStretch(6, 1)
        self.bottom_splitter.addWidget(self.pane_digit_forces)

        # Live Metrics Grid
        met_card = QWidget()
        self.pane_metrics = met_card
        met_card.setMinimumWidth(260)
        mc_l = QGridLayout(met_card)
        mc_l.setContentsMargins(6, 2, 2, 2)
        mc_l.setHorizontalSpacing(6)
        mc_l.setVerticalSpacing(2)

        self.lbl_m_phase = self._add_metric_cell(mc_l, 0, 0, "PHASE", "Idle")
        self.lbl_m_lift = self._add_metric_cell(mc_l, 0, 1, "LIFT DELTA", "+0.0 cm")
        self.lbl_m_vf_score = self._add_metric_cell(mc_l, 0, 2, "GRAB / CANCEL", "-- / --")
        self.lbl_m_disp = self._add_metric_cell(mc_l, 1, 0, "XY DISP", "0.0 cm")
        self.lbl_m_force = self._add_metric_cell(mc_l, 1, 1, "TOTAL FORCE", "0.0 N")
        self.lbl_m_vf_angles = self._add_metric_cell(mc_l, 1, 2, "OPP / WRAP", "-- / --")
        self.lbl_m_sc = self._add_metric_cell(mc_l, 2, 0, "SELF-COLL / SHIELD", "0 / 0")
        self.lbl_m_pose = self._add_metric_cell(mc_l, 2, 1, "LIVE OBJ POSE", "[0.23, 0.00] 25°")
        self.lbl_m_vf_lift = self._add_metric_cell(mc_l, 2, 2, "VIRT LIFT", "--")
        self.lbl_m_two_sided = self._add_metric_cell(mc_l, 0, 3, "2-SIDED GRIP", "--")
        self.lbl_m_digits = self._add_metric_cell(mc_l, 1, 3, "ACTIVE DIGITS", "--")
        self.lbl_m_wiggle = self._add_metric_cell(mc_l, 2, 3, "WIGGLE DIAL", "0%")
        mc_l.setColumnStretch(0, 12)
        mc_l.setColumnStretch(1, 10)
        mc_l.setColumnStretch(2, 10)
        mc_l.setColumnStretch(3, 14)
        mc_l.setRowStretch(3, 1)
        self.bottom_splitter.addWidget(self.pane_metrics)

        self.bottom_splitter.setStretchFactor(0, 1)
        self.bottom_splitter.setStretchFactor(1, 2)
        self.bottom_splitter.setStretchFactor(2, 1)
        self.bottom_splitter.setStretchFactor(3, 3)
        self.bottom_splitter.setSizes([132, 174, 118, 432])
        tf_l.addWidget(self.bottom_splitter)

        self.right_splitter.addWidget(self.telem_frame)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 0)
        self.right_splitter.setSizes([520, 126])
        right_l.addWidget(self.right_splitter, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        left_w = min(430, max(370, int(self.width() * 0.32)))
        splitter.setSizes([left_w, max(700, self.width() - left_w - 20)])

        # ---- Bottom Status Bar ----
        sb = QStatusBar()
        self.status_bar = sb
        self.setStatusBar(sb)
        self.lbl_status = QLabel("Ready.")
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_status.setMinimumWidth(0)
        sb.addWidget(self.lbl_status, stretch=1)

        self._setup_panels_menu()

    @staticmethod
    def _make_toggle_btn(text: str, slot) -> QPushButton:
        b = QPushButton(text)
        b.setCheckable(True)
        b.setObjectName("SmallPresetBtn")
        b.toggled.connect(slot)
        return b

    @staticmethod
    def _make_pip_label(
        tooltip: str,
        width: int = 196,
        height: int = 147,
        resizable: bool = False,
        min_w: int = 108,
        min_h: int = 72,
    ) -> QLabel:
        lbl = QLabel()
        if resizable:
            lbl.setMinimumSize(int(min_w), int(min_h))
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        else:
            lbl.setFixedSize(int(width), int(height))
        lbl.setToolTip(tooltip)
        lbl.setStyleSheet("background-color: #090d13; border: 1px solid #30363d; border-radius: 5px;")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return lbl

    @staticmethod
    def _wrap_pip(title: str, lbl: QLabel) -> QWidget:
        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("MutedLabel")
        l.addWidget(t)
        l.addWidget(lbl, stretch=1)
        return w

    @staticmethod
    def _add_metric_cell(grid: QGridLayout, r: int, c: int, title: str, initial: str) -> QLabel:
        box = QWidget()
        box.setMinimumWidth(62)
        vl = QVBoxLayout(box)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(1)
        tl = QLabel(title)
        tl.setObjectName("MutedLabel")
        tl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tl.setMinimumWidth(0)
        val = QLabel(initial)
        val.setObjectName("MetricValue")
        val.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        val.setMinimumWidth(0)
        vl.addWidget(tl)
        vl.addWidget(val)
        grid.addWidget(box, r, c)
        return val

    def _wire_shortcuts(self) -> None:
        QShortcut(QKeySequence("R"), self).activated.connect(self._on_reset_home)
        QShortcut(QKeySequence("P"), self).activated.connect(self._on_replay_last_exec)
        QShortcut(QKeySequence("F"), self).activated.connect(lambda: self._set_camera_preset("focus"))
        QShortcut(QKeySequence("1"), self).activated.connect(lambda: self._set_camera_preset("isometric"))
        QShortcut(QKeySequence("3"), self).activated.connect(lambda: self._set_camera_preset("top"))
        QShortcut(QKeySequence("4"), self).activated.connect(lambda: self._set_camera_preset("front"))
        QShortcut(QKeySequence("5"), self).activated.connect(lambda: self._set_camera_preset("side"))
        QShortcut(QKeySequence("6"), self).activated.connect(lambda: self._set_camera_preset("head"))
        QShortcut(QKeySequence("C"), self).activated.connect(self.btn_vis_contacts.toggle)
        QShortcut(QKeySequence("T"), self).activated.connect(self.btn_vis_xray.toggle)
        QShortcut(QKeySequence("V"), self).activated.connect(self.btn_vis_tactile.toggle)
        QShortcut(QKeySequence("Ctrl+B"), self).activated.connect(
            lambda: self.set_pane_visible("sidebar", self.sidebar_scroll.isHidden())
        )
        QShortcut(QKeySequence("Ctrl+Shift+B"), self).activated.connect(
            lambda: self.set_pane_visible("bottom_dock", self.telem_frame.isHidden())
        )
        QShortcut(QKeySequence("Ctrl+Shift+C"), self).activated.connect(lambda: self.apply_layout_preset("clean"))
        QShortcut(QKeySequence("Ctrl+Shift+F"), self).activated.connect(lambda: self.apply_layout_preset("full"))
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self).activated.connect(lambda: self.apply_layout_preset("zen"))
        QShortcut(QKeySequence(Qt.Key.Key_Left), self).activated.connect(self._on_step_prev)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self).activated.connect(self._on_step_next)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(self._on_space_play_shortcut)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self).activated.connect(self._on_stop_or_exit_preview)

    def _add_checkable_pane_action(self, label: str, pane_key: str, shortcut: str = "") -> QAction:
        act = QAction(label, self)
        act.setCheckable(True)
        act.setChecked(True)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        act.toggled.connect(lambda chk, k=pane_key: (not self._syncing_panes) and self.set_pane_visible(k, chk))
        self.panels_menu.addAction(act)
        return act

    def _setup_panels_menu(self) -> None:
        self.panels_menu.clear()

        act_full = QAction("Preset: Full Studio (Default)\tCtrl+Shift+F", self)
        act_full.triggered.connect(lambda: self.apply_layout_preset("full"))
        self.panels_menu.addAction(act_full)

        act_clean = QAction("Preset: Clean View (Viewport + Sidebar + Cameras)\tCtrl+Shift+C", self)
        act_clean.triggered.connect(lambda: self.apply_layout_preset("clean"))
        self.panels_menu.addAction(act_clean)

        act_zen = QAction("Preset: Viewport Only / Zen Mode\tCtrl+Shift+Z", self)
        act_zen.triggered.connect(lambda: self.apply_layout_preset("zen"))
        self.panels_menu.addAction(act_zen)

        act_reset_sz = QAction("Reset Pane Sizes", self)
        act_reset_sz.triggered.connect(self.reset_pane_sizes)
        self.panels_menu.addAction(act_reset_sz)

        self.panels_menu.addSeparator()

        self.act_pane_sidebar = self._add_checkable_pane_action("Left Sidebar\tCtrl+B", "sidebar")
        self.act_pane_header_row2 = self._add_checkable_pane_action("Header Views & Overlays Row", "header_row2")
        self.act_pane_vf_bar = self._add_checkable_pane_action("VF 3D Bar & Verdict HUD", "vf_bar")
        self.act_pane_bottom_dock = self._add_checkable_pane_action("Bottom Dock (Cameras & Telemetry)\tCtrl+Shift+B", "bottom_dock")
        self.act_pane_statusbar = self._add_checkable_pane_action("Status Bar", "statusbar")

        self.panels_menu.addSeparator()

        self.act_sec_obj = self._add_checkable_pane_action("Sidebar: Object, Pose & Physics Lab", "sec_obj")
        self.act_sec_head = self._add_checkable_pane_action("Sidebar: Head Camera (3-DOF Gimbal)", "sec_head")
        self.act_sec_tabs = self._add_checkable_pane_action("Sidebar: Manipulation Tabs", "sec_tabs")

        self.panels_menu.addSeparator()

        self.act_bot_wrist = self._add_checkable_pane_action("Bottom: Wrist Camera", "wrist")
        self.act_bot_head = self._add_checkable_pane_action("Bottom: Head Camera (16:9 HD)", "head")
        self.act_bot_forces = self._add_checkable_pane_action("Bottom: 5-Digit Tactile Forces", "forces")
        self.act_bot_metrics = self._add_checkable_pane_action("Bottom: Live Telemetry Metrics", "metrics")

        self._sync_pane_toggles()

    def _on_quick_cameras_toggled(self, checked: bool) -> None:
        if self._syncing_panes:
            return
        self.set_pane_visible("wrist", bool(checked))
        self.set_pane_visible("head", bool(checked))

    def _on_quick_telemetry_toggled(self, checked: bool) -> None:
        if self._syncing_panes:
            return
        self.set_pane_visible("forces", bool(checked))
        self.set_pane_visible("metrics", bool(checked))

    def _rebalance_bottom_splitter(self) -> None:
        widgets = (self.pane_wrist_cam, self.pane_head_cam, self.pane_digit_forces, self.pane_metrics)
        weights = (150, 210, 120, 420)
        vis = [not w.isHidden() for w in widgets]
        total_w = max(600, self.bottom_splitter.width(), self.telem_frame.width() - 16)
        active_weight = sum(wt for v, wt in zip(vis, weights) if v)
        if active_weight <= 0:
            return
        sizes = [max(w.minimumWidth(), int(round(total_w * wt / active_weight))) if v else 0 for w, v, wt in zip(widgets, vis, weights)]
        self.bottom_splitter.setSizes(sizes)

    def _sync_pane_toggles(self) -> None:
        self._syncing_panes = True
        try:
            sb_on = not self.sidebar_scroll.isHidden()
            hdr2_on = not self.hdr_row2_widget.isHidden()
            vf_on = not self.vf_bar.isHidden()
            bot_on = not self.telem_frame.isHidden()
            st_on = not self.status_bar.isHidden()
            obj_on = not self.obj_box.isHidden()
            hd_on = not self.head_box.isHidden()
            tab_on = not self.tabs.isHidden()
            wr_on = not self.pane_wrist_cam.isHidden()
            hdc_on = not self.pane_head_cam.isHidden()
            frc_on = not self.pane_digit_forces.isHidden()
            met_on = not self.pane_metrics.isHidden()

            self.act_pane_sidebar.setChecked(sb_on)
            self.act_pane_header_row2.setChecked(hdr2_on)
            self.act_pane_vf_bar.setChecked(vf_on)
            self.act_pane_bottom_dock.setChecked(bot_on)
            self.act_pane_statusbar.setChecked(st_on)
            self.act_sec_obj.setChecked(obj_on)
            self.act_sec_head.setChecked(hd_on)
            self.act_sec_tabs.setChecked(tab_on)
            self.act_bot_wrist.setChecked(wr_on)
            self.act_bot_head.setChecked(hdc_on)
            self.act_bot_forces.setChecked(frc_on)
            self.act_bot_metrics.setChecked(met_on)

            self.btn_q_sidebar.setChecked(sb_on)
            self.btn_q_cameras.setChecked(bot_on and (wr_on or hdc_on))
            self.btn_q_telemetry.setChecked(bot_on and (frc_on or met_on))
        finally:
            self._syncing_panes = False

    def set_pane_visible(self, pane_key: str, visible: bool) -> None:
        vis = bool(visible)
        key = str(pane_key).strip().lower()
        if key == "sidebar":
            if not vis and not self.sidebar_scroll.isHidden():
                self._saved_sidebar_w = max(340, self.sidebar_scroll.width())
            self.sidebar_scroll.setVisible(vis)
            if vis:
                lw = max(340, int(self._saved_sidebar_w))
                rw = max(400, self.main_splitter.width() - lw - 5)
                self.main_splitter.setSizes([lw, rw])
        elif key == "header_row2":
            self.hdr_row2_widget.setVisible(vis)
        elif key == "vf_bar":
            self.vf_bar.setVisible(vis)
        elif key == "statusbar":
            self.status_bar.setVisible(vis)
        elif key == "sec_obj":
            self.obj_box.setVisible(vis)
        elif key == "sec_head":
            self.head_box.setVisible(vis)
        elif key == "sec_tabs":
            self.tabs.setVisible(vis)
        elif key == "bottom_dock":
            if not vis and not self.telem_frame.isHidden():
                self._saved_bottom_h = max(110, self.telem_frame.height())
            if vis:
                bot_panes = (self.pane_wrist_cam, self.pane_head_cam, self.pane_digit_forces, self.pane_metrics)
                if not any(not x.isHidden() for x in bot_panes):
                    self.pane_wrist_cam.setVisible(True)
                    self.pane_head_cam.setVisible(True)
                self.telem_frame.setVisible(True)
                bh = max(110, int(self._saved_bottom_h))
                th = max(240, self.right_splitter.height() - bh - 5)
                self.right_splitter.setSizes([th, bh])
                self._rebalance_bottom_splitter()
            else:
                self.telem_frame.setVisible(False)
        elif key in ("wrist", "head", "forces", "metrics"):
            pmap = {
                "wrist": self.pane_wrist_cam,
                "head": self.pane_head_cam,
                "forces": self.pane_digit_forces,
                "metrics": self.pane_metrics,
            }
            pmap[key].setVisible(vis)
            bot_panes = (self.pane_wrist_cam, self.pane_head_cam, self.pane_digit_forces, self.pane_metrics)
            any_bot = any(not x.isHidden() for x in bot_panes)
            if vis and self.telem_frame.isHidden():
                self.telem_frame.setVisible(True)
                bh = max(110, int(self._saved_bottom_h))
                th = max(240, self.right_splitter.height() - bh - 5)
                self.right_splitter.setSizes([th, bh])
            elif (not vis) and (not any_bot) and (not self.telem_frame.isHidden()):
                self._saved_bottom_h = max(110, self.telem_frame.height())
                self.telem_frame.setVisible(False)
            if not self.telem_frame.isHidden():
                self._rebalance_bottom_splitter()

        self._sync_pane_toggles()
        self._viewport_dirty = True
        QTimer.singleShot(0, self._rescale_cached_pips)

    def reset_pane_sizes(self) -> None:
        left_w = min(430, max(370, int(self.width() * 0.32)))
        right_w = max(600, self.width() - left_w - 20)
        if not self.sidebar_scroll.isHidden():
            self.main_splitter.setSizes([left_w, right_w])
        if not self.telem_frame.isHidden():
            bh = 126
            self.right_splitter.setSizes([max(260, self.right_splitter.height() - bh - 5), bh])
            self._rebalance_bottom_splitter()
        self._viewport_dirty = True
        QTimer.singleShot(0, self._rescale_cached_pips)

    def apply_layout_preset(self, preset: str) -> None:
        p = str(preset).strip().lower()
        if p == "full":
            for w in (
                self.sidebar_scroll,
                self.obj_box,
                self.head_box,
                self.tabs,
                self.hdr_row2_widget,
                self.vf_bar,
                self.telem_frame,
                self.pane_wrist_cam,
                self.pane_head_cam,
                self.pane_digit_forces,
                self.pane_metrics,
                self.status_bar,
            ):
                w.setVisible(True)
            self.reset_pane_sizes()
        elif p == "clean":
            self.sidebar_scroll.setVisible(True)
            self.obj_box.setVisible(True)
            self.head_box.setVisible(True)
            self.tabs.setVisible(True)
            self.telem_frame.setVisible(True)
            self.pane_wrist_cam.setVisible(True)
            self.pane_head_cam.setVisible(True)

            self.hdr_row2_widget.setVisible(False)
            self.vf_bar.setVisible(False)
            self.pane_digit_forces.setVisible(False)
            self.pane_metrics.setVisible(False)
            self.status_bar.setVisible(False)

            left_w = min(410, max(356, int(self.width() * 0.30)))
            self.main_splitter.setSizes([left_w, max(600, self.width() - left_w - 20)])
            bh = min(220, max(165, int(self.height() * 0.28)))
            self._saved_bottom_h = bh
            self.right_splitter.setSizes([max(260, self.height() - bh - 60), bh])
            self.bottom_splitter.setSizes([430, 570, 0, 0])
        elif p == "zen":
            self.sidebar_scroll.setVisible(False)
            self.hdr_row2_widget.setVisible(False)
            self.vf_bar.setVisible(False)
            self.telem_frame.setVisible(False)
            self.status_bar.setVisible(False)

        self._sync_pane_toggles()
        self._viewport_dirty = True
        QTimer.singleShot(0, self._rescale_cached_pips)

    def _on_any_splitter_moved(self, *_args) -> None:
        self._viewport_dirty = True
        self._rescale_cached_pips()

    def _rescale_cached_pips(self) -> None:
        for lbl in (getattr(self, "lbl_wrist_pip", None), getattr(self, "lbl_head_pip", None)):
            if lbl is None:
                continue
            arr = self._last_pip_frames.get(id(lbl))
            if arr is not None and not lbl.isHidden():
                self._set_pip_pixmap(lbl, arr)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._viewport_dirty = True
        self._rescale_cached_pips()

    def _set_busy(self, busy: bool) -> None:
        for w in (
            self.btn_spawn,
            self.btn_rnd_all,
            self.btn_apply_live,
            self.btn_reset_home,
            self.btn_analyze,
            self.btn_seed_next,
            self.btn_auto_inc_seed,
            self.btn_preview_cand,
            self.btn_exec_pick,
            self.btn_pick_place,
            self.btn_place_held,
            self.btn_preview_push,
            self.btn_exec_push,
            self.btn_step_prev,
            self.btn_play_traj,
            self.btn_step_next,
            self.btn_virt_lift,
            self.btn_replay_play,
            self.btn_replay_restart,
            self.btn_replay_prev,
            self.btn_replay_next,
            self.btn_replay_exit,
        ):
            w.setEnabled(not busy)
        for snap_btn_name in (
            "btn_snap_surface",
            "btn_snap_test_pick",
            "btn_snap_save",
            "btn_snap_demogen",
            "btn_kf_auto",
            "btn_kf_play",
        ):
            sb = getattr(self, snap_btn_name, None)
            if sb is not None:
                sb.setEnabled(not busy)
        if hasattr(self, "btn_replay_exec"):
            has_rep = bool(self.studio.get_exec_replay_info().get("available", False))
            self.btn_replay_exec.setEnabled((not busy) and has_rep)
        self.btn_stop.setEnabled(busy or self.studio.preview_active or getattr(self.studio, "replay_active", False))

    def _selected_push_posture(self) -> str:
        btn = self.push_posture_grp.checkedButton()
        return btn.text() if btn is not None else "auto"

    def _speed_multiplier(self) -> Optional[float]:
        txt = str(self.cmb_speed.currentText() if hasattr(self, "cmb_speed") else "1x").strip().lower()
        if txt == "max":
            return None
        try:
            return max(0.05, float(txt.rstrip("x")))
        except ValueError:
            return 1.0

    def _step_delay_for_speed(self) -> float:
        mult = self._speed_multiplier()
        if mult is None:
            return 0.0
        return 0.020 / mult

    def _run_async(self, label: str, fn: Callable[[Callable[[Dict[str, object]], None]], object], on_done) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_traj_playback()
        self._stop_exec_replay(exit_mode=True)
        self.studio.exit_preview()
        self._viewport_dirty = True
        self._cancel_event = threading.Event()
        self._set_busy(True)
        self.viewport.set_mode_badge(label, "#10b981")
        self._set_status_text(label)

        worker = StudioActionWorker(fn, parent=self, action_label=label)
        self._worker = worker
        self._active_threads.add(worker)
        worker.telemetry.connect(self._on_telemetry)
        log_event("desktop.ui", "action_started", f"Started UI action: {label}", level=logging.INFO)

        def _cleanup_and_call(res):
            self._cancel_event = None
            if self._worker is worker:
                self._worker = None
            self._set_busy(False)
            on_done(res)
            self._sync_exec_replay_ui()
            self._refresh_log_panel()
            self._viewport_dirty = True
            self._update_mode_badge_from_state()

        def _on_fail(msg: str):
            self._cancel_event = None
            if self._worker is worker:
                self._worker = None
            self._set_busy(False)
            self._sync_exec_replay_ui()
            first_line = msg.splitlines()[0] if msg else "Unknown error"
            log_event(
                "desktop.ui",
                "action_error_banner",
                f"UI action '{label}' failed: {first_line}",
                level=logging.ERROR,
                traceback=msg[-1200:],
            )
            self._set_status_text(f"Error: {first_line}")
            self._refresh_log_panel()
            self._update_mode_badge_from_state()

        def _on_thread_finished(w=worker):
            self._active_threads.discard(w)
            w.deleteLater()

        worker.finished_ok.connect(_cleanup_and_call)
        worker.failed.connect(_on_fail)
        worker.finished.connect(_on_thread_finished)
        worker.start()

    def _update_mode_badge_from_state(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if getattr(self.studio, "replay_active", False):
            info = self.studio.get_exec_replay_info()
            n_tot = max(1, int(info.get("total_frames", 1)))
            f_i = int(info.get("frame_idx", 0))
            self.viewport.set_mode_badge(f"EXECUTION REPLAY ({f_i + 1}/{n_tot} — Esc to exit)", "#a78bfa")
        elif self.studio.preview_active:
            self.viewport.set_mode_badge("3D POSE PREVIEW (click Live Sim / Esc)", "#f59e0b")
        else:
            self.viewport.set_mode_badge("LIVE SIMULATION", "#38bdf8")
        self.btn_stop.setEnabled(
            bool(self._worker is not None or self.studio.preview_active or getattr(self.studio, "replay_active", False))
        )

    def _sync_object_fields(self, state: Dict[str, object], sync_sliders: bool = True) -> None:
        pose = state.get("pose") if isinstance(state.get("pose"), dict) else {}
        px = float(pose.get("x", state.get("x", self.sl_x.value())))
        py = float(pose.get("y", state.get("y", self.sl_y.value())))
        r_deg = float(pose.get("roll_deg", state.get("roll_deg", self.sl_roll.value())))
        p_deg = float(pose.get("pitch_deg", state.get("pitch_deg", self.sl_pitch.value())))
        y_deg = float(pose.get("yaw_deg", state.get("yaw_deg", self.sl_yaw.value())))
        if sync_sliders:
            self.sl_x.set_value(px, emit=False)
            self.sl_y.set_value(py, emit=False)
            self.sl_roll.set_value(r_deg, emit=False)
            self.sl_pitch.set_value(p_deg, emit=False)
            self.sl_yaw.set_value(y_deg, emit=False)
            self.sl_mass.set_value(float(state["mass_kg"]), emit=False)
            self.sl_mu.set_value(float(state["friction_mu"]), emit=False)
        self.lbl_m_pose.setText(f"[{px:.2f}, {py:.2f}] {y_deg:.0f}°")
        tgt_txt = f"{self.studio.target_shape_label}  •  m={float(state['mass_kg']):.2f}kg  •  mu={float(state['friction_mu']):.2f}"
        self.lbl_target_pill.setText(tgt_txt)
        self.lbl_target_pill.setToolTip(tgt_txt)
        summary_plain = str(state["summary"]).replace("**", "").replace("`", "")
        self.lbl_obj_summary.setText(summary_plain)
        self._set_status_text(str(state.get("status", "")).replace("**", "").replace("`", ""))
        self._refresh_snap_insight()
        self._viewport_dirty = True

    def _sync_live_pose_ui(self) -> None:
        summary, actual_mass, actual_mu, pose = self.studio.get_live_target_summary()
        if not pose:
            return
        self.sl_x.set_value(float(pose["x"]), emit=False)
        self.sl_y.set_value(float(pose["y"]), emit=False)
        self.sl_roll.set_value(float(pose["roll_deg"]), emit=False)
        self.sl_pitch.set_value(float(pose["pitch_deg"]), emit=False)
        self.sl_yaw.set_value(float(pose["yaw_deg"]), emit=False)
        self.lbl_m_pose.setText(f"[{float(pose['x']):.2f}, {float(pose['y']):.2f}] {float(pose['yaw_deg']):.0f}°")
        if summary:
            tgt_txt = f"{self.studio.target_shape_label}  •  m={actual_mass:.2f}kg  •  mu={actual_mu:.2f}"
            self.lbl_target_pill.setText(tgt_txt)
            self.lbl_target_pill.setToolTip(tgt_txt)
            self.lbl_obj_summary.setText(summary.replace("**", "").replace("`", ""))

    def _populate_candidates_table(self, res: Dict[str, object]) -> None:
        plans = res["plans"]
        self._syncing_table = True
        self.tbl_cands.setRowCount(len(plans))
        for row_i, p in enumerate(plans):
            part_short = p.part_name.replace(f"{self.studio.target_body_name}_", "")
            flabel = format_finger_label(p.active_digits, p.engagement_level == "palm_power")
            cam_mm = p.min_wrist_cam_clearance_m * 1000.0
            wrap_deg = float(getattr(p, "wrap_angle_deg", 0.0))
            is_loop = bool(getattr(p, "is_closed_loop", False))
            wrap_txt = f"{wrap_deg:.0f}°" if wrap_deg > 1.0 else "--"
            vals = [
                str(row_i),
                p.finger_subset,
                flabel,
                part_short,
                wrap_txt,
                f"{p.wrench_quality.q1_score:.2f}",
                f"{cam_mm:.0f}mm",
                "YES" if p.sim_verified else "NO",
                f"{p.total_score:.2f}",
            ]
            for col_i, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if col_i in (0, 2, 4, 5, 6, 7, 8):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col_i == 4:
                    item.setForeground(QColor("#2dd4bf" if is_loop else ("#34d399" if wrap_deg >= 130.0 else "#9ca3af")))
                if col_i == 6:
                    item.setForeground(QColor("#34d399" if cam_mm >= 11.0 else "#f87171"))
                if col_i == 7:
                    item.setForeground(QColor("#34d399" if p.sim_verified else "#9ca3af"))
                self.tbl_cands.setItem(row_i, col_i, item)
        if plans:
            self.tbl_cands.selectRow(0)
        self._syncing_table = False
        self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
        self._update_mode_badge_from_state()

    def _sync_grabability_hud(self, hud: Optional[Dict[str, object]] = None) -> None:
        if hud is not None:
            h = hud
        else:
            running_w = self._worker is not None and self._worker.isRunning()
            h = self.studio.get_grabability_hud_dict(non_blocking=running_w)
            if h is None:
                return
        n_tot = int(h.get("total_frames", 0))
        f_idx = int(h.get("frame_idx", 0))
        self.sl_traj_frame.blockSignals(True)
        self.sl_traj_frame.setRange(0, max(0, n_tot - 1))
        self.sl_traj_frame.setValue(max(0, min(f_idx, max(0, n_tot - 1))))
        self.sl_traj_frame.blockSignals(False)
        self.lbl_traj_frame.setText(f"{f_idx}/{max(0, n_tot - 1)}" if n_tot > 0 else "0/0")

        if not bool(h.get("has_metrics", False)):
            self.lbl_m_vf_score.setText("-- / --")
            self.lbl_m_vf_angles.setText("-- / --")
            self.lbl_m_vf_lift.setText("--")
            self.lbl_vf_verdict.setText("VF Ready — Run Analyze or Next >")
            self.lbl_vf_verdict.setStyleSheet(
                "background-color: #1c2430; border: 1px solid #2d3b4e; border-radius: 6px; padding: 3px 10px; color: #7dd3fc; font-weight: 600;"
            )
            return

        sc_pct = float(h["grab_score_pct"])
        can_pct = float(h["field_canceled_pct"])
        opp_deg = float(h["opposition_angle_deg"])
        wrp_deg = float(h["wrap_angle_deg"])
        vl_pass = bool(h["virtual_lift_pass"])
        vl_m = float(h["virtual_lift_margin"]) * 100.0
        is_gr = bool(h["is_grabbed"])
        is_lp = bool(h["is_closed_loop"])

        self.lbl_m_vf_score.setText(f"{sc_pct:.0f}% / {can_pct:.0f}%")
        self.lbl_m_vf_angles.setText(f"{opp_deg:.0f}° / {wrp_deg:.0f}°")
        if vl_pass:
            self.lbl_m_vf_lift.setText(f"PASS (+{vl_m:.0f}%)")
        else:
            rsn = str(h.get("virtual_lift_reason", ""))
            self.lbl_m_vf_lift.setText("WAIT" if rsn == "Not run" else "FAIL")

        lift_tag = f"Lift +{vl_m:.0f}%" if vl_pass else ("Lift --" if str(h.get("virtual_lift_reason", "")) == "Not run" else "Lift FAIL")
        if is_gr and is_lp:
            verdict_txt = f"CLOSED LOOP • {sc_pct:.0f}% | Wrap {wrp_deg:.0f}° | Opp {opp_deg:.0f}° | {lift_tag}"
            self.lbl_vf_verdict.setText(verdict_txt)
            self.lbl_vf_verdict.setToolTip(verdict_txt)
            self.lbl_vf_verdict.setStyleSheet(
                "background-color: #0d2e2b; border: 1px solid #2dd4bf; border-radius: 6px; padding: 2px 7px; font-size: 11px; color: #5eead4; font-weight: 700;"
            )
        elif is_gr:
            verdict_txt = f"GRABBED • {sc_pct:.0f}% | Opp {opp_deg:.0f}° | Cancel {can_pct:.0f}% | {lift_tag}"
            self.lbl_vf_verdict.setText(verdict_txt)
            self.lbl_vf_verdict.setToolTip(verdict_txt)
            self.lbl_vf_verdict.setStyleSheet(
                "background-color: #0f2d21; border: 1px solid #10b981; border-radius: 6px; padding: 2px 7px; font-size: 11px; color: #34d399; font-weight: 700;"
            )
        else:
            verdict_txt = f"OPEN/SEARCH • {sc_pct:.0f}% | Opp {opp_deg:.0f}° | Wrap {wrp_deg:.0f}° | Pen {float(h['max_penetration_mm']):.1f}mm"
            self.lbl_vf_verdict.setText(verdict_txt)
            self.lbl_vf_verdict.setToolTip(verdict_txt)
            self.lbl_vf_verdict.setStyleSheet(
                "background-color: #2c200d; border: 1px solid #f59e0b; border-radius: 6px; padding: 2px 7px; font-size: 11px; color: #fbbf24; font-weight: 700;"
            )

    def _selected_cand_str(self) -> str:
        row = self.tbl_cands.currentRow()
        return str(max(0, row))

    # ---- Slots ----

    def _on_vis_changed(self) -> None:
        self.studio.set_vis_options(
            contacts=self.btn_vis_contacts.isChecked(),
            forces=self.btn_vis_forces.isChecked(),
            com=self.btn_vis_com.isChecked(),
            tactile_sites=self.btn_vis_tactile.isChecked(),
            transparent=self.btn_vis_xray.isChecked(),
        )
        self._viewport_dirty = True

    def _on_vf_vis_changed(self) -> None:
        self.studio.set_vf_overlay_flags(
            show_obj_arrows=self.btn_vf_obj.isChecked(),
            show_shell_arrows=self.btn_vf_shell.isChecked(),
            show_hand_arrows=self.btn_vf_hand.isChecked(),
            show_closure=self.btn_vf_halo.isChecked(),
            show_skeleton=self.btn_vf_skel.isChecked(),
            show_collision=self.btn_vf_col.isChecked(),
        )
        self._viewport_dirty = True

    def _on_vf_option_changed(self) -> None:
        is_vf = self.cmb_engine.currentText() == "vector_field"
        self.vf_lab_frame.setEnabled(is_vf)
        self.studio.set_vf_options(
            grasp_engine=self.cmb_engine.currentText(),
            vf_field_type=self.cmb_vf_field.currentText(),
            vf_solver=self.cmb_vf_solver.currentText(),
            vf_preset=self.cmb_vf_preset.currentText(),
            vf_decay_lambda=self.sl_vf_lambda.value(),
            vf_oppose_weight=self.sl_vf_oppose.value(),
            vf_spiral_loop_weight=self.sl_vf_loop.value(),
        )
        self._viewport_dirty = True

    def _on_obj_opacity_changed(self, alpha: float) -> None:
        self.studio.set_object_opacity(float(alpha))
        self._viewport_dirty = True

    def _stop_traj_playback(self) -> None:
        self._playing_incremental = False
        if hasattr(self, "_traj_timer") and self._traj_timer.isActive():
            self._traj_timer.stop()
        if hasattr(self, "btn_play_traj"):
            self.btn_play_traj.blockSignals(True)
            self.btn_play_traj.setChecked(False)
            self.btn_play_traj.setText("Play")
            self.btn_play_traj.blockSignals(False)

    def _on_step_prev(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_traj_playback()
        res = self.studio.step_preview_frame(-1)
        self._sync_grabability_hud(res["hud"])
        self.lbl_status.setText(str(res["status"]))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_step_next(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_traj_playback()
        res = self.studio.step_preview_frame(+1)
        self._sync_grabability_hud(res["hud"])
        self.lbl_status.setText(str(res["status"]))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_traj_slider_changed(self, iv: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_traj_playback()
        res = self.studio.set_preview_trajectory_frame(int(iv))
        self._sync_grabability_hud(res["hud"])
        self.lbl_status.setText(str(res["status"]))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_toggle_play_traj(self, checked: bool) -> None:
        if checked:
            if self._worker is not None and self._worker.isRunning():
                self._stop_traj_playback()
                return
            hud = self.studio.get_grabability_hud_dict()
            n_tot = int(hud.get("total_frames", 0))
            if n_tot > 1:
                self._playing_incremental = False
                if int(hud.get("frame_idx", 0)) >= n_tot - 1:
                    r0 = self.studio.set_preview_trajectory_frame(0)
                    self._sync_grabability_hud(r0["hud"])
                    self._viewport_dirty = True
            else:
                self._playing_incremental = True
            self.btn_play_traj.setText("Pause")
            self._traj_timer.start()
        else:
            self._stop_traj_playback()

    def _on_space_play_shortcut(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self.tabs.currentIndex() == getattr(self, "_snap_tab_idx", -1) and self._webcam_worker is not None:
            self._on_snap_freeze_webcam()
            return
        self.btn_play_traj.toggle()

    def _on_traj_play_tick(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_traj_playback()
            return
        hud0 = self.studio.get_grabability_hud_dict()
        n_tot = int(hud0.get("total_frames", 0))
        cur_i = int(hud0.get("frame_idx", 0))
        if (not self._playing_incremental) and n_tot > 1 and cur_i >= n_tot - 1:
            self._stop_traj_playback()
            return
        if self._playing_incremental and cur_i >= 24:
            self._stop_traj_playback()
            return
        res = self.studio.step_preview_frame(+1)
        self._sync_grabability_hud(res["hud"])
        self.lbl_status.setText(str(res["status"]))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()
        if (not self._playing_incremental) and int(res["frame_idx"]) >= max(0, int(res["total_frames"]) - 1):
            self._stop_traj_playback()

    def _on_run_virtual_lift(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        res = self.studio.run_virtual_lift_test()
        self._sync_grabability_hud(res["hud"])
        self.lbl_status.setText(str(res["status"]))
        self._viewport_dirty = True

    def _set_camera_preset(self, preset: str) -> None:
        self.studio.update_camera(preset)
        self._viewport_dirty = True

    def _on_place_preset_changed(self, label: str) -> None:
        if label in PLACE_PRESETS:
            x, y, z = PLACE_PRESETS[label]
            self.sl_px.set_value(x, emit=False)
            self.sl_py.set_value(y, emit=False)
            self.sl_pz.set_value(z, emit=False)

    def _record_clean_spawn_pose(self) -> None:
        self._clean_spawn_pose = (
            float(self.sl_x.value()),
            float(self.sl_y.value()),
            str(self.cmb_pose.currentText()),
            float(self.sl_roll.value()),
            float(self.sl_pitch.value()),
            float(self.sl_yaw.value()),
        )

    def _on_spawn_scene(self) -> None:
        self._record_clean_spawn_pose()
        args = (
            self.cmb_shape.currentText(),
            int(self.spn_seed.value()),
            int(self.spn_clutter.value()),
            self.chk_ovr_phys.isChecked(),
            self.sl_mass.value(),
            self.sl_mu.value(),
            self.sl_x.value(),
            self.sl_y.value(),
            self.cmb_pose.currentText(),
            self.sl_roll.value(),
            self.sl_pitch.value(),
            self.sl_yaw.value(),
        )

        def _done(res):
            self.tbl_cands.setRowCount(0)
            self._sync_object_fields(res, sync_sliders=True)
            self._sync_grabability_hud()
            self._sync_ab_scene_info()
            self._sync_head_camera_ui()
            if self._start_timers:
                self.studio.warm_warp_async()

        self._run_async("Spawning Scene...", lambda _cb: self.studio.spawn_scene(*args), _done)

    def _refresh_shape_choices(self) -> None:
        cur = self.cmb_shape.currentText()
        flt = self.cmb_asset_filter.currentText() if hasattr(self, "cmb_asset_filter") else "All"
        items: List[str] = []
        if flt in ("All", "Procedural"):
            items.extend(OBJECT_CHOICES)
        if flt in ("All", "USDCraft Rigid", "USDCraft Articulated", "USDCraft Soft/Cloth/Cable"):
            pmap = {
                "All": None,
                "USDCraft Rigid": ("rigid",),
                "USDCraft Articulated": ("articulated",),
                "USDCraft Soft/Cloth/Cable": ("flex_soft", "flex_cloth", "flex_rod"),
            }
            for e in list_usdcraft_assets(DEFAULT_USDCRAFT_CATALOG, physics_filter=pmap[flt]):
                items.append(f"usdcraft:{e.asset_id} ({e.physics_type}: {e.category})")
        if not items:
            items = list(OBJECT_CHOICES)
        self.cmb_shape.blockSignals(True)
        self.cmb_shape.clear()
        self.cmb_shape.addItems(items)
        if cur in items:
            self.cmb_shape.setCurrentText(cur)
        self.cmb_shape.blockSignals(False)

    def _on_randomize_all(self) -> None:
        new_seed = int(time.time() * 1000) % 100000
        self.spn_seed.setValue(new_seed)
        self.cmb_pose.setCurrentText("Random 3D")
        self._on_spawn_scene()

    def _on_apply_live(self) -> None:
        self._record_clean_spawn_pose()
        args = (
            self.sl_x.value(),
            self.sl_y.value(),
            self.cmb_pose.currentText(),
            self.sl_roll.value(),
            self.sl_pitch.value(),
            self.sl_yaw.value(),
            self.chk_ovr_phys.isChecked(),
            self.sl_mass.value(),
            self.sl_mu.value(),
        )

        def _done(res):
            self.tbl_cands.setRowCount(0)
            self._sync_object_fields(res, sync_sliders=True)
            self._sync_grabability_hud()
            self._sync_ab_scene_info()
            self._sync_head_camera_ui()
            if self._start_timers:
                self.studio.warm_warp_async()

        self._run_async("Applying Pose & Physics...", lambda _cb: self.studio.update_object_live(*args), _done)

    def _on_reset_home(self) -> None:
        def _done(res):
            self.lbl_m_phase.setText("Home")
            self.lbl_status.setText(str(res[3]).replace("`", ""))
            self._sync_live_pose_ui()
            self._sync_grabability_hud()
            self._sync_head_camera_ui()

        self._run_async("Resetting Robot & Settling...", lambda _cb: self.studio.reset_robot_home(), _done)

    def _on_next_grasp_seed(self) -> None:
        self.spn_grasp_seed.setValue(min(999999, int(self.spn_grasp_seed.value()) + 1))

    def _on_neural_reflex_toggled(self, checked: bool) -> None:
        st = self.studio.set_neural_reflex_options(enabled=bool(checked))
        self._refresh_neural_status_ui(st)

    def _on_auto_hardcase_toggled(self, checked: bool) -> None:
        st = self.studio.set_neural_reflex_options(auto_log_hard_cases=bool(checked))
        self._refresh_neural_status_ui(st)

    def _on_reload_brain(self) -> None:
        st = self.studio.reload_neural_checkpoint()
        self.chk_neural_reflex.blockSignals(True)
        self.chk_neural_reflex.setChecked(bool(st.get("enabled", False)))
        self.chk_neural_reflex.blockSignals(False)
        self._refresh_neural_status_ui(st)
        self.lbl_status.setText(
            f"EGGROLL Brain reloaded (gen={st.get('generation', '--')}, hard_cases={st.get('hard_case_count', 0)})."
        )

    def _refresh_neural_status_ui(self, st: Optional[Dict[str, object]] = None) -> None:
        info = st if isinstance(st, dict) else self.studio.get_neural_status()
        v_pass = info.get("val_pass_rate")
        pass_txt = f"{float(v_pass) * 100.0:.1f}%" if v_pass is not None else "--"
        t_objs = info.get("trained_objects") or []
        objs_txt = ", ".join(str(o) for o in t_objs) if t_objs else "auto"
        self.chk_neural_reflex.setToolTip(
            f"Checkpoint: {info.get('ckpt_path')} | Exists: {info.get('ckpt_exists')} | "
            f"Gen: {info.get('generation', '--')} | Val Pass: {pass_txt} | Trained: {objs_txt}"
        )
        self.chk_auto_hardcase.setToolTip(
            f"Automatically saves failed/1-finger cases to evolution/hard_cases/ (Logged: {info.get('hard_case_count', 0)})"
        )

    def consume_seed_for_analyze(self) -> int:
        seed = int(self.spn_grasp_seed.value())
        if self.btn_auto_inc_seed.isChecked():
            self.spn_grasp_seed.setValue(min(999999, seed + 1))
        return seed

    def consume_seed_for_execute(self) -> int:
        return self.consume_seed_for_analyze()

    def _on_analyze_grasps(self) -> None:
        topo = self.cmb_topo.currentText()
        style = self.cmb_grip_style.currentText()
        posture = self.cmb_unused_posture.currentText()
        g_seed = self.consume_seed_for_analyze()
        ver = self.chk_verify_sim.isChecked()
        topk = int(self.spn_topk.value())
        g_ovr = self.chk_grip_ovr.isChecked()
        g_val = self.sl_grip_scale.value()
        eng = self.cmb_engine.currentText()
        vf_ft = self.cmb_vf_field.currentText()
        vf_slv = self.cmb_vf_solver.currentText()
        vf_prs = self.cmb_vf_preset.currentText()
        vf_lam = self.sl_vf_lambda.value()
        vf_opp = self.sl_vf_oppose.value()
        vf_lp = self.sl_vf_loop.value()
        imp_lvl = self.sl_snap_improv.value() if hasattr(self, "sl_snap_improv") else 0.35

        def _done(res):
            self._populate_candidates_table(res)
            self._set_status_text(str(res["status"]).replace("**", "").replace("`", ""))
            self._sync_live_pose_ui()
            self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)

        self._run_async(
            "Analyzing Grasps...",
            lambda _cb: self.studio.analyze_grasps(
                topo,
                ver,
                topk,
                g_ovr,
                g_val,
                grasp_seed=g_seed,
                grip_style=style,
                unused_posture=posture,
                grasp_engine=eng,
                vf_field_type=vf_ft,
                vf_solver=vf_slv,
                vf_preset=vf_prs,
                vf_decay_lambda=vf_lam,
                vf_oppose_weight=vf_opp,
                vf_spiral_loop_weight=vf_lp,
                improv_level=imp_lvl,
            ),
            _done,
        )

    def _on_cand_row_selected(self) -> None:
        if self._syncing_table or not self.studio.ranked_plans:
            return
        self._on_preview_selected_cand()

    def _on_preview_selected_cand(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if not self.studio.ranked_plans:
            self._on_analyze_grasps()
            return
        self._stop_traj_playback()
        _, _, _, msg = self.studio.preview_grasp_candidate(self._selected_cand_str())
        self.lbl_status.setText(msg.replace("**", "").replace("`", ""))
        self._sync_grabability_hud()
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_exit_preview(self) -> None:
        self._stop_traj_playback()
        self.studio.exit_preview()
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_execute_pick(self, also_place: bool = False) -> None:
        was_previewing = bool(self.studio.preview_active)
        cand = self._selected_cand_str()
        px, py, pz, pclr = self.sl_px.value(), self.sl_py.value(), self.sl_pz.value(), self.sl_pclr.value()
        delay = self._step_delay_for_speed()
        topo = self.cmb_topo.currentText()
        style = self.cmb_grip_style.currentText()
        posture = self.cmb_unused_posture.currentText()
        g_seed = self.consume_seed_for_execute()
        ver = self.chk_verify_sim.isChecked()
        topk = int(self.spn_topk.value())
        g_ovr = self.chk_grip_ovr.isChecked()
        g_val = self.sl_grip_scale.value()
        max_att = 2 if self.chk_auto_retry.isChecked() else 1
        eng = self.cmb_engine.currentText()
        vf_ft = self.cmb_vf_field.currentText()
        vf_slv = self.cmb_vf_solver.currentText()
        vf_prs = self.cmb_vf_preset.currentText()
        vf_lam = self.sl_vf_lambda.value()
        vf_opp = self.sl_vf_oppose.value()
        vf_lp = self.sl_vf_loop.value()
        use_reflex = None if self.chk_neural_reflex.isChecked() else False
        log_hc = self.chk_auto_hardcase.isChecked()

        def _job(cb):
            return self.studio.execute_pick(
                cand,
                also_place=also_place,
                place_x=px,
                place_y=py,
                place_z=pz,
                place_clearance=pclr,
                record_video=False,
                on_frame=cb,
                cancel_event=self._cancel_event,
                step_delay_s=delay,
                topology_filter=topo,
                verify_in_sim=ver,
                top_k_verify=topk,
                grip_override_enabled=g_ovr,
                grip_override_val=g_val,
                max_attempts=max_att,
                grasp_seed=g_seed,
                grip_style=style,
                unused_posture=posture,
                grasp_engine=eng,
                vf_field_type=vf_ft,
                vf_solver=vf_slv,
                vf_preset=vf_prs,
                vf_decay_lambda=vf_lam,
                vf_oppose_weight=vf_opp,
                vf_spiral_loop_weight=vf_lp,
                use_neural_reflex=use_reflex,
                log_hard_case=log_hc,
                step_delay_fn=self._step_delay_for_speed,
                replan_on_seed_change=(not was_previewing),
            )

        def _done(res):
            if res.get("replan_res") is not None:
                self._populate_candidates_table(res["replan_res"])
            elif also_place:
                self.tbl_cands.setRowCount(0)
            self._set_status_text(str(res["status"]).replace("**", "").replace("`", ""))
            self.lbl_m_phase.setText("Done")
            self._sync_live_pose_ui()
            self._sync_grabability_hud()
            self._refresh_neural_status_ui()

        lbl = "PICK & PLACE" if also_place else "PICK & LIFT"
        self._run_async(lbl, _job, _done)

    def _on_execute_place_held(self) -> None:
        px, py, pz, pclr = self.sl_px.value(), self.sl_py.value(), self.sl_pz.value(), self.sl_pclr.value()
        delay = self._step_delay_for_speed()
        use_reflex = None if self.chk_neural_reflex.isChecked() else False
        log_hc = self.chk_auto_hardcase.isChecked()

        def _job(cb):
            return self.studio.execute_place_held(
                px,
                py,
                pz,
                pclr,
                record_video=False,
                on_frame=cb,
                cancel_event=self._cancel_event,
                step_delay_s=delay,
                use_neural_reflex=use_reflex,
                log_hard_case=log_hc,
                step_delay_fn=self._step_delay_for_speed,
            )

        def _done(res):
            self.tbl_cands.setRowCount(0)
            self._set_status_text(str(res["status"]).replace("**", "").replace("`", ""))
            self.lbl_m_phase.setText("Placed")
            self._sync_live_pose_ui()
            self._sync_grabability_hud()
            self._refresh_neural_status_ui()

        self._run_async("GENTLE PLACE", _job, _done)

    def _on_preview_push(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        ang = self.sl_push_ang.value()
        dist = self.sl_push_dist.value()
        posture = self._selected_push_posture()
        _, _, _, msg = self.studio.preview_push(ang, dist, posture)
        self.lbl_status.setText(msg.replace("`", ""))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_execute_push(self) -> None:
        ang = self.sl_push_ang.value()
        dist = self.sl_push_dist.value()
        posture = self._selected_push_posture()
        delay = self._step_delay_for_speed()
        use_reflex = None if self.chk_neural_reflex.isChecked() else False
        log_hc = self.chk_auto_hardcase.isChecked()

        def _job(cb):
            return self.studio.execute_push(
                ang,
                dist,
                posture,
                record_video=False,
                on_frame=cb,
                cancel_event=self._cancel_event,
                step_delay_s=delay,
                use_neural_reflex=use_reflex,
                log_hard_case=log_hc,
                step_delay_fn=self._step_delay_for_speed,
            )

        def _done(res):
            self.tbl_cands.setRowCount(0)
            self._set_status_text(str(res["status"]).replace("**", "").replace("`", ""))
            self.lbl_m_phase.setText("Pushed")
            self._sync_live_pose_ui()
            self._refresh_neural_status_ui()

        self._run_async("ANTI-TIP PUSH", _job, _done)

    def _on_stop_or_exit_preview(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.lbl_status.setText("Stopping trajectory...")
        elif getattr(self.studio, "replay_active", False):
            self._stop_exec_replay(exit_mode=True)
        elif self.studio.preview_active:
            self._on_exit_preview()

    def _on_telemetry(self, telem: Dict[str, object]) -> None:
        if telem.get("_refresh_only"):
            self._viewport_dirty = True
            return
        phase = str(telem.get("phase", ""))
        if phase:
            self.viewport.set_mode_badge(f"EXECUTING: {phase}", "#10b981")
            self.lbl_m_phase.setText(phase)
            self.lbl_m_phase.setToolTip(phase)
        if "lift_cm" in telem:
            self.lbl_m_lift.setText(f"{float(telem['lift_cm']):+.1f} cm")
        if "disp_cm" in telem:
            self.lbl_m_disp.setText(f"{float(telem['disp_cm']):.1f} cm")
        if "total_force_N" in telem:
            self.lbl_m_force.setText(f"{float(telem['total_force_N']):.1f} N")
        if "sc" in telem and "sh" in telem:
            self.lbl_m_sc.setText(f"{int(telem['sc'])} / {int(telem['sh'])}")
        if "is_two_sided" in telem:
            two_ok = bool(telem["is_two_sided"])
            opp_deg = float(telem.get("opp_angle_deg", 0.0))
            dig_str = str(telem.get("active_digits", "--"))
            if two_ok:
                self.lbl_m_two_sided.setText(f"YES ({opp_deg:.0f}°)")
                self.lbl_m_two_sided.setStyleSheet("color: #34d399;")
            else:
                self.lbl_m_two_sided.setText(f"NO ({opp_deg:.0f}°)")
                self.lbl_m_two_sided.setStyleSheet("color: #fbbf24;")
            dig_short = self._compact_digits_str(dig_str)
            self.lbl_m_digits.setText(dig_short)
            self.lbl_m_digits.setToolTip(dig_str)
        if "wiggle_pct" in telem:
            self.lbl_m_wiggle.setText(f"{float(telem['wiggle_pct']):.0f}%")
        obj_pos = telem.get("obj_pos")
        obj_rpy = telem.get("obj_rpy")
        if isinstance(obj_pos, list) and len(obj_pos) == 3 and isinstance(obj_rpy, list) and len(obj_rpy) == 3:
            self.lbl_m_pose.setText(f"[{float(obj_pos[0]):.2f}, {float(obj_pos[1]):.2f}] {float(obj_rpy[2]):.0f}°")
        digits = telem.get("digit_forces_5")
        if isinstance(digits, list) and len(digits) == 5:
            for bar, fval in zip(self._digit_bars, digits):
                bar.setValue(min(300, max(0, int(round(float(fval) * 10.0)))))
                bar.setFormat(f"{float(fval):.1f} N")
        if "head_deg_3d" in telem:
            self._sync_head_camera_ui(telem)
        self._viewport_dirty = True

    def _sync_head_camera_ui(self, info: Optional[Dict[str, object]] = None) -> None:
        if info is None or ("head_deg_3d" not in info and "qpos_deg" not in info):
            st = self.studio.get_head_camera_status()
        else:
            st = info
        degs = st.get("qpos_deg") or st.get("head_deg_3d") or [0.0, 0.0, 0.0]
        if isinstance(degs, list) and len(degs) >= 3:
            self.sl_head_pan.set_value(float(degs[0]), emit=False)
            self.sl_head_tilt.set_value(float(degs[1]), emit=False)
            self.sl_head_roll.set_value(float(degs[2]), emit=False)
        auto_on = st.get("auto_track", st.get("head_auto_track"))
        if auto_on is not None:
            self.chk_head_autotrack.blockSignals(True)
            self.chk_head_autotrack.setChecked(bool(auto_on))
            self.chk_head_autotrack.blockSignals(False)
        arm_vis = float(st.get("arm_visible_fraction", 0.0))
        self.lbl_head_framing.setText(f"Arm: {arm_vis * 100.0:.0f}%")

    def _on_head_autotrack_toggled(self, checked: bool) -> None:
        st = self.studio.set_head_auto_track(bool(checked))
        self._sync_head_camera_ui(st)
        self._viewport_dirty = True

    def _on_head_gimbal_slider_changed(self, from_roll: bool = False) -> None:
        disable_auto = (not from_roll) and self.chk_head_autotrack.isChecked()
        st = self.studio.set_head_gimbal_manual(
            self.sl_head_pan.value(),
            self.sl_head_tilt.value(),
            self.sl_head_roll.value(),
            immediate=True,
            disable_auto=disable_auto,
        )
        self._sync_head_camera_ui(st)
        self._viewport_dirty = True

    def _on_head_center(self) -> None:
        st = self.studio.center_head_on_hand(immediate=True)
        self._sync_head_camera_ui(st)
        self._viewport_dirty = True

    def _on_head_neutral(self) -> None:
        st = self.studio.reset_head_neutral(immediate=True)
        self._sync_head_camera_ui(st)
        self._viewport_dirty = True

    def _set_pip_pixmap(self, lbl: QLabel, rgb: np.ndarray) -> None:
        if rgb is None or rgb.ndim != 3:
            return
        rc = np.ascontiguousarray(rgb)
        self._last_pip_frames[id(lbl)] = rc
        h, w, _ = rc.shape
        qi = QImage(rc.tobytes(), w, h, rc.strides[0], QImage.Format.Format_RGB888).copy()
        target_sz = lbl.contentsRect().size()
        if target_sz.width() <= 2 or target_sz.height() <= 2:
            target_sz = QSize(max(120, lbl.minimumWidth()), max(90, lbl.minimumHeight()))
        pix = QPixmap.fromImage(qi).scaled(
            target_sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        lbl.setPixmap(pix)

    @staticmethod
    def _entry_matches_filter(entry, flt: str) -> bool:
        if flt == "ANOMALY+":
            return bool(entry.anomaly_code) or entry.levelno >= logging.ERROR
        if flt == "WARN+":
            return entry.levelno >= logging.WARNING or bool(entry.anomaly_code)
        if flt == "INFO+":
            return entry.levelno >= logging.INFO or bool(entry.anomaly_code)
        return True

    @staticmethod
    def _format_log_entry_html(entry) -> str:
        if entry.levelno >= logging.ERROR:
            clr = "#f87171"
        elif entry.anomaly_code:
            clr = "#fbbf24"
        elif entry.levelno >= logging.WARNING:
            clr = "#f59e0b"
        elif entry.levelno >= logging.INFO:
            clr = "#7dd3fc"
        else:
            clr = "#8b949e"
        txt = html.escape(entry.format_line(include_context=True))
        return f'<span style="color:{clr};white-space:pre;">{txt}</span>'

    def _update_log_counters_ui(self, stats: Dict[str, object]) -> None:
        w = int(stats.get("warning_count", 0))
        e = int(stats.get("error_count", 0))
        a = int(stats.get("anomaly_count", 0))
        self.lbl_log_counts.setText(f"Warn: {w} | Err: {e} | Anom: {a}")
        lpath = str(stats.get("log_path", "--"))
        self.lbl_log_file.setText(f"Log: {lpath}")
        self.lbl_log_file.setToolTip(lpath)
        issues = e + a
        tab_title = f"Logs ({issues})" if issues > 0 else "Logs"
        if hasattr(self, "_logs_tab_idx"):
            self.tabs.setTabText(self._logs_tab_idx, tab_title)

    def _refresh_log_panel(self) -> None:
        if not hasattr(self, "txt_logs"):
            return
        mgr = get_log_manager()
        entries, latest_seq = mgr.get_entries_since(self._log_cursor)
        if entries:
            self._log_cursor = max(self._log_cursor, latest_seq)
            flt = self.cmb_log_filter.currentText() if hasattr(self, "cmb_log_filter") else "ALL"
            for e in entries:
                if e.seq <= self._log_min_floor_seq:
                    continue
                if self._entry_matches_filter(e, flt):
                    self.txt_logs.appendHtml(self._format_log_entry_html(e))
            self._update_log_counters_ui(mgr.get_stats())
        elif self._log_cursor == 0:
            self._log_cursor = latest_seq
            self._update_log_counters_ui(mgr.get_stats())

    def _rebuild_log_panel(self) -> None:
        if not hasattr(self, "txt_logs"):
            return
        self.txt_logs.clear()
        self._log_cursor = self._log_min_floor_seq
        mgr = get_log_manager()
        self._update_log_counters_ui(mgr.get_stats())
        self._refresh_log_panel()

    def _on_clear_log_view(self) -> None:
        self._log_min_floor_seq = int(get_log_manager().get_stats().get("latest_seq", 0))
        self._rebuild_log_panel()

    def _on_copy_log_path(self) -> None:
        lpath = str(get_log_manager().get_stats().get("log_path", ""))
        cb = QApplication.clipboard()
        if cb is not None and lpath:
            cb.setText(lpath)
        self._set_status_text(f"Copied log path: {lpath}")
        return None


    def _build_snap_tab(self, tab_snap: QWidget) -> None:
        ensure_starter_archetypes()
        outer_l = QVBoxLayout(tab_snap)
        outer_l.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer_l.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(2, 4, 4, 6)
        bl.setSpacing(6)

        self.lbl_snap_status = QLabel("Pose skeleton hand via sliders/joints/webcam, build N keyframes, Test Pick & Save.")
        self.lbl_snap_status.setObjectName("ValueBadge")
        self.lbl_snap_status.setWordWrap(True)
        self.lbl_snap_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bl.addWidget(self.lbl_snap_status)

        self.lbl_snap_insight = QLabel("Insight: Ready")
        self.lbl_snap_insight.setObjectName("MutedLabel")
        self.lbl_snap_insight.setWordWrap(True)
        self.lbl_snap_insight.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bl.addWidget(self.lbl_snap_insight)

        # ---- Presets & Saved Snapshots ----
        lib_box = QGroupBox("1. Human Archetype && Snapshot Library")
        lib_l = QVBoxLayout(lib_box)
        lib_l.setSpacing(4)

        row_arch = QHBoxLayout()
        row_arch.setSpacing(4)
        self.cmb_snap_archetype = QComboBox()
        self._make_compact_combo(self.cmb_snap_archetype, min_chars=8)
        for arch in ARCHETYPE_NAMES:
            self.cmb_snap_archetype.addItem(arch.replace("_", " ").title(), arch)
        row_arch.addWidget(self.cmb_snap_archetype, stretch=1)
        self.btn_snap_apply_arch = QPushButton("Apply")
        self.btn_snap_apply_arch.setObjectName("SmallPresetBtn")
        self.btn_snap_apply_arch.setMinimumWidth(52)
        self.btn_snap_apply_arch.clicked.connect(self._on_snap_apply_archetype)
        row_arch.addWidget(self.btn_snap_apply_arch)
        lib_l.addLayout(row_arch)

        row_saved = QHBoxLayout()
        row_saved.setSpacing(4)
        self.cmb_snap_saved = QComboBox()
        self._make_compact_combo(self.cmb_snap_saved, min_chars=8)
        row_saved.addWidget(self.cmb_snap_saved, stretch=1)
        for attr_name, text, tip, slot in (
            ("btn_snap_load", "Load", "Load selected snapshot", self._on_snap_load_saved),
            ("btn_snap_delete", "Del", "Delete selected snapshot", self._on_snap_delete_saved),
            ("btn_snap_refresh", "Ref", "Refresh snapshot library", self._refresh_saved_snapshots_combo),
        ):
            btn = QPushButton(text)
            btn.setObjectName("SmallPresetBtn")
            btn.setMinimumWidth(44)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            setattr(self, attr_name, btn)
            row_saved.addWidget(btn)
        lib_l.addLayout(row_saved)
        bl.addWidget(lib_box)

        # ---- 6-DoF Object-Relative Wrist Pose ----
        pose_box = QGroupBox("2. Object-Relative Wrist Pose")
        pose_l = QVBoxLayout(pose_box)
        pose_l.setSpacing(2)
        self.sl_snap_dx = SliderField("dX (m)", -0.15, 0.15, -0.07, 0.004, "{:+.3f}")
        self.sl_snap_dy = SliderField("dY (m)", -0.15, 0.15, 0.0, 0.004, "{:+.3f}")
        self.sl_snap_dz = SliderField("dZ (m)", 0.01, 0.18, 0.088, 0.004, "{:+.3f}")
        self.sl_snap_roll = SliderField("Roll (deg)", -90.0, 90.0, 0.0, 3.0, "{:+.0f}")
        self.sl_snap_pitch = SliderField("Pitch (deg)", -90.0, 90.0, 22.0, 3.0, "{:+.0f}")
        self.sl_snap_yaw = SliderField("Yaw (deg)", -180.0, 180.0, 0.0, 5.0, "{:+.0f}")
        for sl_p in (
            self.sl_snap_dx, self.sl_snap_dy, self.sl_snap_dz,
            self.sl_snap_roll, self.sl_snap_pitch, self.sl_snap_yaw,
        ):
            sl_p.valueChanged.connect(self._on_snap_pose_changed)
            pose_l.addWidget(sl_p)
        bl.addWidget(pose_box)

        # ---- 6 Human Eigengrasp Synergies ----
        syn_box = QGroupBox("3. Human Eigengrasp Synergies (18-DoF)")
        syn_l = QVBoxLayout(syn_box)
        syn_l.setSpacing(2)
        self.sl_syn_aperture = SliderField("Aperture", 0.0, 1.0, 0.45, 0.02, "{:.2f}")
        self.sl_syn_pinch = SliderField("Pinch Flex", 0.0, 1.0, 0.78, 0.02, "{:.2f}")
        self.sl_syn_power = SliderField("Power Curl", 0.0, 1.0, 0.15, 0.02, "{:.2f}")
        self.sl_syn_thumb = SliderField("Thumb Opp", 0.0, 1.0, 0.85, 0.02, "{:.2f}")
        self.sl_syn_spread = SliderField("Spread", -1.0, 1.0, 0.0, 0.04, "{:+.2f}")
        self.sl_syn_scoop = SliderField("Scoop Tilt", 0.0, 1.0, 0.10, 0.02, "{:.2f}")
        for sl_s in (
            self.sl_syn_aperture, self.sl_syn_pinch, self.sl_syn_power,
            self.sl_syn_thumb, self.sl_syn_spread, self.sl_syn_scoop,
        ):
            sl_s.valueChanged.connect(self._on_snap_synergy_changed)
            syn_l.addWidget(sl_s)

        self.chk_snap_show_pre = QCheckBox("Preview Open Pre-Shape")
        self.chk_snap_show_pre.toggled.connect(lambda _chk: self._update_snap_preview())
        syn_l.addWidget(self.chk_snap_show_pre)
        bl.addWidget(syn_box)

        # ---- Direct 25-DoF Joint-Level Controls (7 Arm + 18 Hand) ----
        jnt_hdr = QHBoxLayout()
        jnt_hdr.setSpacing(4)
        self.btn_toggle_arm_joints = QPushButton("Arm Joints (7D)")
        self.btn_toggle_arm_joints.setCheckable(True)
        self.btn_toggle_arm_joints.setObjectName("SmallPresetBtn")
        self.btn_toggle_arm_joints.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_toggle_arm_joints.setMinimumWidth(44)
        jnt_hdr.addWidget(self.btn_toggle_arm_joints)

        self.btn_toggle_hand_joints = QPushButton("Hand Joints (18D)")
        self.btn_toggle_hand_joints.setCheckable(True)
        self.btn_toggle_hand_joints.setObjectName("SmallPresetBtn")
        self.btn_toggle_hand_joints.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_toggle_hand_joints.setMinimumWidth(44)
        jnt_hdr.addWidget(self.btn_toggle_hand_joints)
        bl.addLayout(jnt_hdr)

        self.arm_joints_box = QGroupBox("3b. Direct Franka Arm Joints (rad)")
        arm_j_l = QVBoxLayout(self.arm_joints_box)
        arm_j_l.setSpacing(2)
        self.sl_arm_j: List[SliderField] = []
        for j_i, j_lbl in enumerate(FRANKA_JOINT_LABELS):
            sl_a = SliderField(
                j_lbl,
                float(FRANKA_ACT_LOWER[j_i]),
                float(FRANKA_ACT_UPPER[j_i]),
                float(self._snap_current_q_arm[j_i]),
                0.02,
                "{:+.2f}",
            )
            sl_a.valueChanged.connect(self._on_snap_arm_joint_changed)
            arm_j_l.addWidget(sl_a)
            self.sl_arm_j.append(sl_a)
        self.btn_arm_home_joints = QPushButton("Home Arm Joints")
        self.btn_arm_home_joints.setObjectName("SmallPresetBtn")
        self.btn_arm_home_joints.clicked.connect(self._on_snap_home_arm_joints)
        arm_j_l.addWidget(self.btn_arm_home_joints)
        self.arm_joints_box.setVisible(False)
        self.btn_toggle_arm_joints.toggled.connect(self.arm_joints_box.setVisible)
        bl.addWidget(self.arm_joints_box)

        self.hand_joints_box = QGroupBox("3c. Direct Shadow Hand Joints (rad)")
        hand_j_l = QVBoxLayout(self.hand_joints_box)
        hand_j_l.setSpacing(4)
        dig_row = QHBoxLayout()
        dig_row.setSpacing(3)
        self.digit_tab_stack = QStackedWidget()
        self._digit_tab_btns: List[QPushButton] = []
        self.sl_hand_j: Dict[int, SliderField] = {}
        _, init_qg = HumanEigengraspModel.synergies_to_hand_18d(self._current_snap_synergies())
        for d_idx, d_name in enumerate(("TH", "FF", "MF", "RF", "LF")):
            btn_d = QPushButton(d_name)
            btn_d.setCheckable(True)
            btn_d.setChecked(d_idx == 0)
            btn_d.setObjectName("SmallPresetBtn")
            btn_d.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn_d.setMinimumWidth(34)
            btn_d.clicked.connect(lambda _c=False, idx=d_idx: self._select_hand_digit_page(idx))
            dig_row.addWidget(btn_d)
            self._digit_tab_btns.append(btn_d)

            page = QWidget()
            pl = QVBoxLayout(page)
            pl.setContentsMargins(0, 0, 0, 0)
            pl.setSpacing(2)
            for j_idx, j_lbl in SHADOW_JOINT_LABELS_BY_DIGIT[d_name]:
                sl_h = SliderField(
                    j_lbl,
                    float(SHADOW_ACT_LOWER[j_idx]),
                    float(SHADOW_ACT_UPPER[j_idx]),
                    float(init_qg[j_idx]),
                    0.02,
                    "{:+.2f}",
                )
                sl_h.valueChanged.connect(self._on_snap_hand_joint_changed)
                pl.addWidget(sl_h)
                self.sl_hand_j[j_idx] = sl_h
            pl.addStretch(1)
            self.digit_tab_stack.addWidget(page)
        hand_j_l.addLayout(dig_row)
        hand_j_l.addWidget(self.digit_tab_stack)
        self.hand_joints_box.setVisible(False)
        self.btn_toggle_hand_joints.toggled.connect(self.hand_joints_box.setVisible)
        bl.addWidget(self.hand_joints_box)

        # ---- Webcam 21-Keypoint Hand Freeze ----
        cam_box = QGroupBox("4. Live Webcam Hand Capture")
        cam_l = QVBoxLayout(cam_box)
        cam_l.setSpacing(4)
        row_cam = QHBoxLayout()
        row_cam.setSpacing(4)
        self.btn_snap_webcam = QPushButton("Start Webcam")
        self.btn_snap_webcam.setCheckable(True)
        self.btn_snap_webcam.setObjectName("SmallPresetBtn")
        self.btn_snap_webcam.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_snap_webcam.setMinimumWidth(44)
        self.btn_snap_webcam.toggled.connect(self._on_snap_webcam_toggled)
        row_cam.addWidget(self.btn_snap_webcam)

        self.btn_snap_freeze = QPushButton("Freeze [Space]")
        self.btn_snap_freeze.setObjectName("SmallPresetBtn")
        self.btn_snap_freeze.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_snap_freeze.setMinimumWidth(44)
        self.btn_snap_freeze.clicked.connect(self._on_snap_freeze_webcam)
        row_cam.addWidget(self.btn_snap_freeze)
        cam_l.addLayout(row_cam)

        self.lbl_snap_cam_status = QLabel("Webcam: Off")
        self.lbl_snap_cam_status.setObjectName("MutedLabel")
        self.lbl_snap_cam_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        cam_l.addWidget(self.lbl_snap_cam_status)
        bl.addWidget(cam_box)

        # ---- Surface Snap, Physics Verification & DemoGen ----
        act_box = QGroupBox("5. Snap, Test && DemoGen VLA")
        act_l = QVBoxLayout(act_box)
        act_l.setSpacing(4)

        row_snap_run = QHBoxLayout()
        row_snap_run.setSpacing(4)
        self.btn_snap_surface = QPushButton("Snap Surface")
        self.btn_snap_surface.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_snap_surface.setMinimumWidth(44)
        self.btn_snap_surface.clicked.connect(self._on_snap_surface)
        row_snap_run.addWidget(self.btn_snap_surface)

        self.btn_snap_test_pick = QPushButton("Test Pick")
        self.btn_snap_test_pick.setObjectName("ExecBtn")
        self.btn_snap_test_pick.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_snap_test_pick.setMinimumWidth(44)
        self.btn_snap_test_pick.clicked.connect(self._on_snap_test_pick)
        row_snap_run.addWidget(self.btn_snap_test_pick)
        act_l.addLayout(row_snap_run)

        row_save = QHBoxLayout()
        row_save.setSpacing(4)
        self.txt_snap_name = QLineEdit()
        self.txt_snap_name.setPlaceholderText("Snapshot name...")
        self.txt_snap_name.setMinimumWidth(72)
        row_save.addWidget(self.txt_snap_name, stretch=1)

        self.btn_snap_save = QPushButton("Save")
        self.btn_snap_save.setMinimumWidth(52)
        self.btn_snap_save.clicked.connect(self._on_snap_save)
        row_save.addWidget(self.btn_snap_save)
        act_l.addLayout(row_save)

        row_dg = QHBoxLayout()
        row_dg.setSpacing(4)
        lbl_dg = QLabel("Eps")
        lbl_dg.setObjectName("MutedLabel")
        row_dg.addWidget(lbl_dg)
        self.spn_demogen_count = QSpinBox()
        self.spn_demogen_count.setRange(1, 200)
        self.spn_demogen_count.setValue(5)
        self.spn_demogen_count.setFixedWidth(54)
        row_dg.addWidget(self.spn_demogen_count)
        self.btn_snap_demogen = QPushButton("Gen VLA Demos")
        self.btn_snap_demogen.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_snap_demogen.setMinimumWidth(44)
        self.btn_snap_demogen.clicked.connect(self._on_snap_demogen)
        row_dg.addWidget(self.btn_snap_demogen, stretch=1)
        act_l.addLayout(row_dg)

        self.sl_snap_improv = SliderField("Improv Level", 0.0, 1.0, 0.35, 0.05, "{:.2f}")
        act_l.addWidget(self.sl_snap_improv)
        bl.addWidget(act_box)

        # ---- N-Keyframe Sequencer (Middle ★ = Ideal Grasp) ----
        kf_box = QGroupBox("6. N-Keyframe Trajectory (★ = Ideal Grasp)")
        kf_l = QVBoxLayout(kf_box)
        kf_l.setSpacing(4)

        self.lst_keyframes = QListWidget()
        self.lst_keyframes.setFixedHeight(84)
        self.lst_keyframes.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.lst_keyframes.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.lst_keyframes.setStyleSheet(
            "QListWidget { background-color: #090d13; border: 1px solid #30363d; border-radius: 5px; font-size: 11px; }"
            "QListWidget::item { padding: 2px 4px; }"
            "QListWidget::item:selected { background-color: #154d71; color: #ffffff; }"
        )
        self.lst_keyframes.currentRowChanged.connect(self._on_kf_row_selected)
        kf_l.addWidget(self.lst_keyframes)

        row_kf_btns = QHBoxLayout()
        row_kf_btns.setSpacing(3)
        for attr_name, text, tip, slot in (
            ("btn_kf_add", "+ Add", "Capture current 25-DoF pose as a new keyframe", self._on_kf_add),
            ("btn_kf_update", "Upd", "Overwrite selected keyframe with current 25-DoF pose", self._on_kf_update),
            ("btn_kf_set_grasp", "★ Grasp", "Mark selected keyframe as the middle Ideal Grasp", self._on_kf_set_grasp),
            ("btn_kf_del", "Del", "Remove selected keyframe", self._on_kf_delete),
        ):
            bk = QPushButton(text)
            bk.setObjectName("SmallPresetBtn")
            bk.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            bk.setMinimumWidth(38)
            bk.setToolTip(tip)
            bk.clicked.connect(slot)
            setattr(self, attr_name, bk)
            row_kf_btns.addWidget(bk)
        kf_l.addLayout(row_kf_btns)

        row_kf_auto = QHBoxLayout()
        row_kf_auto.setSpacing(4)
        lbl_kfn = QLabel("N")
        lbl_kfn.setObjectName("MutedLabel")
        row_kf_auto.addWidget(lbl_kfn)
        self.spn_kf_auto_n = QSpinBox()
        self.spn_kf_auto_n.setRange(3, 9)
        self.spn_kf_auto_n.setValue(5)
        self.spn_kf_auto_n.setFixedWidth(44)
        row_kf_auto.addWidget(self.spn_kf_auto_n)

        self.btn_kf_auto = QPushButton("Auto N-KF")
        self.btn_kf_auto.setObjectName("SmallPresetBtn")
        self.btn_kf_auto.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_kf_auto.setMinimumWidth(44)
        self.btn_kf_auto.clicked.connect(self._on_kf_auto_generate)
        row_kf_auto.addWidget(self.btn_kf_auto)

        self.btn_kf_play = QPushButton("Play KFs")
        self.btn_kf_play.setObjectName("SmallPresetBtn")
        self.btn_kf_play.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_kf_play.setMinimumWidth(44)
        self.btn_kf_play.clicked.connect(self._on_kf_play)
        row_kf_auto.addWidget(self.btn_kf_play)
        kf_l.addLayout(row_kf_auto)

        bl.addWidget(kf_box)
        bl.addStretch(1)

        self._refresh_saved_snapshots_combo()
        self._refresh_snap_insight()

    def _refresh_saved_snapshots_combo(self) -> None:
        if not hasattr(self, "cmb_snap_saved"):
            return
        cur_id = self.cmb_snap_saved.currentData()
        self.cmb_snap_saved.clear()
        for snap in SnapshotLibrary.list_snapshots(DEFAULT_SNAPSHOT_DIR):
            badge = "[OK] " if snap.verified else ("[*] " if snap.source != "archetype_seed" else "")
            self.cmb_snap_saved.addItem(f"{badge}{snap.name}", snap.snapshot_id)
        if cur_id:
            idx = self.cmb_snap_saved.findData(cur_id)
            if idx >= 0:
                self.cmb_snap_saved.setCurrentIndex(idx)

    def _current_snap_rel_pose(self) -> Tuple[List[float], List[float]]:
        rel_xyz = [
            float(self.sl_snap_dx.value()),
            float(self.sl_snap_dy.value()),
            float(self.sl_snap_dz.value()),
        ]
        rel_rpy = [
            float(self.sl_snap_roll.value()),
            float(self.sl_snap_pitch.value()),
            float(self.sl_snap_yaw.value()),
        ]
        return rel_xyz, rel_rpy

    def _current_snap_synergies(self) -> Dict[str, float]:
        return {
            "aperture": float(self.sl_syn_aperture.value()),
            "pinch_flex": float(self.sl_syn_pinch.value()),
            "power_curl": float(self.sl_syn_power.value()),
            "thumb_opp": float(self.sl_syn_thumb.value()),
            "finger_spread": float(self.sl_syn_spread.value()),
            "scoop_tilt": float(self.sl_syn_scoop.value()),
        }

    def _current_snap_joints(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._snap_custom_q_hand is not None:
            qp, qg = self._snap_custom_q_hand
            return qp.copy(), qg.copy()
        return HumanEigengraspModel.synergies_to_hand_18d(self._current_snap_synergies())

    def _apply_snap_sliders_from_values(
        self,
        rel_xyz: Sequence[float],
        rel_rpy_deg: Sequence[float],
        synergies: Optional[Dict[str, float]] = None,
    ) -> None:
        self._syncing_snap = True
        try:
            self.sl_snap_dx.set_value(float(rel_xyz[0]), emit=False)
            self.sl_snap_dy.set_value(float(rel_xyz[1]), emit=False)
            self.sl_snap_dz.set_value(float(rel_xyz[2]), emit=False)
            self.sl_snap_roll.set_value(float(rel_rpy_deg[0]), emit=False)
            self.sl_snap_pitch.set_value(float(rel_rpy_deg[1]), emit=False)
            self.sl_snap_yaw.set_value(float(rel_rpy_deg[2]), emit=False)
            if synergies:
                self.sl_syn_aperture.set_value(float(synergies.get("aperture", 0.45)), emit=False)
                self.sl_syn_pinch.set_value(float(synergies.get("pinch_flex", 0.78)), emit=False)
                self.sl_syn_power.set_value(float(synergies.get("power_curl", 0.15)), emit=False)
                self.sl_syn_thumb.set_value(float(synergies.get("thumb_opp", 0.85)), emit=False)
                self.sl_syn_spread.set_value(float(synergies.get("finger_spread", 0.0)), emit=False)
                self.sl_syn_scoop.set_value(float(synergies.get("scoop_tilt", 0.0)), emit=False)
        finally:
            self._syncing_snap = False

    def _sync_joint_sliders_silent(
        self,
        q_arm_7d: Optional[Sequence[float]] = None,
        q_hand_18d: Optional[Sequence[float]] = None,
    ) -> None:
        self._syncing_snap = True
        try:
            if q_arm_7d is not None and hasattr(self, "sl_arm_j"):
                qa = np.asarray(q_arm_7d, dtype=np.float64).reshape(7)
                self._snap_current_q_arm = qa.copy()
                for j_i, sl_a in enumerate(self.sl_arm_j):
                    sl_a.set_value(float(qa[j_i]), emit=False)
            if q_hand_18d is not None and hasattr(self, "sl_hand_j"):
                qh = np.asarray(q_hand_18d, dtype=np.float64).reshape(18)
                for j_i, sl_h in self.sl_hand_j.items():
                    sl_h.set_value(float(qh[j_i]), emit=False)
        finally:
            self._syncing_snap = False

    def _select_hand_digit_page(self, idx: int) -> None:
        self.digit_tab_stack.setCurrentIndex(int(idx))
        for b_i, btn in enumerate(self._digit_tab_btns):
            btn.setChecked(b_i == int(idx))

    def _refresh_snap_insight(self) -> None:
        if not hasattr(self, "lbl_snap_insight"):
            return
        try:
            res = self.studio.get_taught_affordance_summary(DEFAULT_SNAPSHOT_DIR)
            self.lbl_snap_insight.setText(str(res.get("summary", "Insight: --")))
        except Exception:
            pass

    def _refresh_keyframes_list_ui(self, select_idx: Optional[int] = None) -> None:
        if not hasattr(self, "lst_keyframes"):
            return
        self._syncing_snap = True
        try:
            self.lst_keyframes.clear()
            for ki, kfd in enumerate(self._snap_keyframes):
                star = "★ " if ki == int(self._snap_grasp_kf_idx) else ""
                lbl = str(kfd.get("label", f"KF {ki}"))
                role = str(kfd.get("role", "waypoint"))
                item = QListWidgetItem(f"[{ki}] {star}{lbl} ({role})")
                self.lst_keyframes.addItem(item)
            if self._snap_keyframes:
                pick_i = (
                    max(0, min(int(select_idx), len(self._snap_keyframes) - 1))
                    if select_idx is not None
                    else max(0, min(self._snap_grasp_kf_idx, len(self._snap_keyframes) - 1))
                )
                self.lst_keyframes.setCurrentRow(pick_i)
        finally:
            self._syncing_snap = False

    def _schedule_snap_preview(self, mode: str) -> None:
        if self._syncing_snap or (self._worker is not None and self._worker.isRunning()):
            return
        self._pending_snap_mode = mode
        if not self._start_timers:
            self._flush_snap_preview(fast_preview=False)
            return
        if not self._snap_preview_timer.isActive():
            self._snap_preview_timer.start(30)
        self._snap_metrics_timer.start(180)

    def _flush_snap_preview(self, fast_preview: bool = False) -> None:
        mode = self._pending_snap_mode
        if not mode or self._syncing_snap or (self._worker is not None and self._worker.isRunning()):
            return
        if not fast_preview:
            self._pending_snap_mode = None
        if mode == "arm_joint":
            qa = np.array([sl.value() for sl in self.sl_arm_j], dtype=np.float64)
            self._snap_current_q_arm = qa.copy()
            qp, qg = self._current_snap_joints()
            show_grasp = not self.chk_snap_show_pre.isChecked()
            res = self.studio.preview_joint_pose(
                qa, qg if show_grasp else qp, q_hand_pre=qp, fast_preview=fast_preview
            )
            self._apply_snap_sliders_from_values(res["rel_xyz"], res["rel_rpy_deg"], None)
            self._snap_source = "direct_joint_edit"
            self.lbl_snap_status.setText(str(res["status"]))
            self._set_status_text(str(res["status"]))
            if not fast_preview:
                self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
            self._viewport_dirty = True
            self._update_mode_badge_from_state()
        elif mode == "hand_joint":
            qh = np.array([self.sl_hand_j[j].value() for j in range(18)], dtype=np.float64)
            from tactile.human_grasp_snapshots import make_preshape_from_grasp

            ap = float(self.sl_syn_aperture.value())
            qp = make_preshape_from_grasp(qh, aperture=ap)
            self._snap_custom_q_hand = (qp, qh)
            self._snap_source = "direct_joint_edit"
            if hasattr(self, "btn_toggle_arm_joints") and self.btn_toggle_arm_joints.isChecked():
                res = self.studio.preview_joint_pose(
                    self._snap_current_q_arm, qh, q_hand_pre=qp, fast_preview=fast_preview
                )
                self.lbl_snap_status.setText(str(res["status"]))
                self._set_status_text(str(res["status"]))
                if not fast_preview:
                    self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
                self._viewport_dirty = True
                self._update_mode_badge_from_state()
            else:
                self._update_snap_preview(fast_preview=fast_preview)
        else:
            self._update_snap_preview(fast_preview=fast_preview)

    def _on_snap_arm_joint_changed(self, _v: float) -> None:
        self._schedule_snap_preview("arm_joint")

    def _on_snap_home_arm_joints(self) -> None:
        qa_home = self.studio.synth.planner.FRANKA_HOME.copy()
        self._sync_joint_sliders_silent(q_arm_7d=qa_home, q_hand_18d=None)
        self._pending_snap_mode = "arm_joint"
        self._flush_snap_preview(fast_preview=False)

    def _on_snap_hand_joint_changed(self, _v: float) -> None:
        self._schedule_snap_preview("hand_joint")

    def _on_kf_add(self) -> None:
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        _, qg = self._current_snap_joints()
        idx_new = len(self._snap_keyframes)
        is_first_mid = idx_new == 0
        role = "grasp" if is_first_mid else "waypoint"
        label = "Ideal Grasp" if is_first_mid else f"Waypoint {idx_new}"
        kfd = self.studio.capture_current_keyframe(
            label=label,
            role=role,
            q_arm_7d=self._snap_current_q_arm,
            q_hand_18d=qg,
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
        )
        kfd["kf_index"] = idx_new
        self._snap_keyframes.append(kfd)
        if self._snap_grasp_kf_idx < 0:
            self._snap_grasp_kf_idx = idx_new
        self._refresh_keyframes_list_ui(select_idx=idx_new)
        self.lbl_snap_status.setText(f"Captured KF #{idx_new} ({label}).")

    def _on_kf_update(self) -> None:
        row = self.lst_keyframes.currentRow()
        if not (0 <= row < len(self._snap_keyframes)):
            self._on_kf_add()
            return
        old = self._snap_keyframes[row]
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        _, qg = self._current_snap_joints()
        kfd = self.studio.capture_current_keyframe(
            label=str(old.get("label", f"KF {row}")),
            role=str(old.get("role", "waypoint")),
            q_arm_7d=self._snap_current_q_arm,
            q_hand_18d=qg,
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
        )
        kfd["kf_index"] = row
        self._snap_keyframes[row] = kfd
        self._refresh_keyframes_list_ui(select_idx=row)
        self.lbl_snap_status.setText(f"Updated KF #{row} ({kfd['label']}).")

    def _on_kf_set_grasp(self) -> None:
        row = self.lst_keyframes.currentRow()
        if not (0 <= row < len(self._snap_keyframes)):
            return
        for ki, kfd in enumerate(self._snap_keyframes):
            if ki == row:
                kfd["role"] = "grasp"
                if "Ideal Grasp" not in str(kfd.get("label", "")):
                    kfd["label"] = "Ideal Grasp"
            elif str(kfd.get("role", "")) == "grasp":
                kfd["role"] = "waypoint"
                kfd["label"] = f"Waypoint {ki}"
        self._snap_grasp_kf_idx = row
        self._refresh_keyframes_list_ui(select_idx=row)
        self.lbl_snap_status.setText(f"Marked KF #{row} as ★ Ideal Grasp.")

    def _on_kf_delete(self) -> None:
        row = self.lst_keyframes.currentRow()
        if not (0 <= row < len(self._snap_keyframes)):
            return
        self._snap_keyframes.pop(row)
        for ki, kfd in enumerate(self._snap_keyframes):
            kfd["kf_index"] = ki
        if not self._snap_keyframes:
            self._snap_grasp_kf_idx = -1
        elif row == self._snap_grasp_kf_idx:
            self._snap_grasp_kf_idx = len(self._snap_keyframes) // 2
            self._snap_keyframes[self._snap_grasp_kf_idx]["role"] = "grasp"
        elif row < self._snap_grasp_kf_idx:
            self._snap_grasp_kf_idx -= 1
        self._refresh_keyframes_list_ui(select_idx=min(row, max(0, len(self._snap_keyframes) - 1)))

    def _on_kf_auto_generate(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        qp, qg = self._current_snap_joints()
        n_kf = int(self.spn_kf_auto_n.value())
        res = self.studio.auto_generate_keyframes(
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
            q_arm_7d=self._snap_current_q_arm,
            q_hand_pre=qp,
            q_hand_grasp=qg,
            n_keyframes=n_kf,
        )
        self._snap_keyframes = list(res["keyframes"])
        self._snap_grasp_kf_idx = int(res["grasp_keyframe_idx"])
        self._refresh_keyframes_list_ui(select_idx=self._snap_grasp_kf_idx)
        self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
        self.lbl_snap_status.setText(str(res["status"]))
        self._set_status_text(str(res["status"]))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_kf_row_selected(self, row: int) -> None:
        if self._syncing_snap or not (0 <= row < len(self._snap_keyframes)):
            return
        kfd = self._snap_keyframes[row]
        qa = np.asarray(kfd.get("q_arm_7d", self._snap_current_q_arm), dtype=np.float64).reshape(7)
        qh = np.asarray(kfd.get("q_hand_18d", self._current_snap_joints()[1]), dtype=np.float64).reshape(18)
        from tactile.human_grasp_snapshots import make_preshape_from_grasp

        qp = make_preshape_from_grasp(qh, aperture=float(self.sl_syn_aperture.value()))
        self._snap_custom_q_hand = (qp, qh)
        self._sync_joint_sliders_silent(q_arm_7d=qa, q_hand_18d=qh)
        res = self.studio.preview_joint_pose(qa, qh, q_hand_pre=qp)
        self._apply_snap_sliders_from_values(res["rel_xyz"], res["rel_rpy_deg"], None)
        self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_kf_play(self) -> None:
        if not self._snap_keyframes:
            self._on_kf_auto_generate()
            return
        res = self.studio.preview_keyframe_sequence(self._snap_keyframes, start_idx=0)
        self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
        self._viewport_dirty = True
        if not self.btn_play_traj.isChecked():
            self.btn_play_traj.setChecked(True)

    def _update_snap_preview(self, fast_preview: bool = False) -> None:
        if self._syncing_snap or (self._worker is not None and self._worker.isRunning()):
            return
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        qp, qg = self._current_snap_joints()
        show_grasp = not self.chk_snap_show_pre.isChecked()
        res = self.studio.preview_human_snapshot(
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
            q_hand_pre=qp,
            q_hand_grasp=qg,
            show_grasp_pose=show_grasp,
            active_digits=self._snap_active_digits,
            engagement_level=self._snap_engagement_level,
            fast_preview=fast_preview,
        )
        self._sync_joint_sliders_silent(q_arm_7d=res.get("q_arm_7d"), q_hand_18d=qg if show_grasp else qp)
        self.lbl_snap_status.setText(str(res["status"]))
        self._set_status_text(f"Snap Preview: {res['status']}")
        if not fast_preview:
            self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_snap_pose_changed(self, _v: float) -> None:
        self._schedule_snap_preview("pose")

    def _on_snap_synergy_changed(self, _v: float) -> None:
        if self._syncing_snap:
            return
        self._snap_custom_q_hand = None
        self._snap_source = "studio_slider"
        self._schedule_snap_preview("pose")

    def _on_snap_apply_archetype(self) -> None:
        arch = str(self.cmb_snap_archetype.currentData() or "precision_pinch")
        st = self.studio.get_snapshot_state_for_archetype(arch)
        self._snap_active_digits = list(st["active_digits"])
        self._snap_engagement_level = str(st["engagement_level"])
        self._snap_custom_q_hand = None
        self._snap_source = "studio_slider"
        self._snap_keyframes = []
        self._snap_grasp_kf_idx = -1
        self._refresh_keyframes_list_ui()
        self._apply_snap_sliders_from_values(st["rel_xyz"], st["rel_rpy_deg"], st["synergies"])
        self._update_snap_preview()

    def _on_snap_load_saved(self) -> None:
        sid = self.cmb_snap_saved.currentData()
        if not sid:
            return
        snap = SnapshotLibrary.load_snapshot(str(sid), DEFAULT_SNAPSHOT_DIR)
        idx_a = self.cmb_snap_archetype.findData(snap.grasp_archetype)
        if idx_a >= 0:
            self.cmb_snap_archetype.setCurrentIndex(idx_a)
        self._snap_active_digits = list(snap.active_digits or ["TH", "FF", "MF", "RF", "LF"])
        self._snap_engagement_level = str(snap.engagement_level or "precision")
        self._snap_source = str(snap.source or "studio_slider")
        self._snap_custom_q_hand = (
            np.asarray(snap.q_hand_pre_18d, dtype=np.float64),
            np.asarray(snap.q_hand_grasp_18d, dtype=np.float64),
        )
        self._snap_keyframes = [dict(k) for k in (snap.keyframes or [])]
        self._snap_grasp_kf_idx = int(snap.grasp_keyframe_idx) if self._snap_keyframes else -1
        self._apply_snap_sliders_from_values(snap.rel_xyz_ui, snap.rel_rpy_deg_ui, snap.synergies)
        self.txt_snap_name.setText(str(snap.name))
        self._refresh_keyframes_list_ui()
        if self._snap_keyframes:
            res = self.studio.preview_keyframe_sequence(self._snap_keyframes, start_idx=max(0, self._snap_grasp_kf_idx))
            k_mid = self._snap_keyframes[max(0, min(self._snap_grasp_kf_idx, len(self._snap_keyframes) - 1))]
            self._sync_joint_sliders_silent(
                q_arm_7d=k_mid.get("q_arm_7d"), q_hand_18d=k_mid.get("q_hand_18d")
            )
            self.lbl_snap_status.setText(str(res["status"]))
            self._sync_grabability_hud(res.get("hud") if isinstance(res.get("hud"), dict) else None)
            self._viewport_dirty = True
            self._update_mode_badge_from_state()
        else:
            self._update_snap_preview()

    def _on_snap_delete_saved(self) -> None:
        sid = self.cmb_snap_saved.currentData()
        if not sid:
            return
        if str(sid).startswith("archetype_"):
            self.lbl_snap_status.setText("Built-in starter archetypes are preserved; delete only custom snapshots.")
            return
        if SnapshotLibrary.delete_snapshot(str(sid), DEFAULT_SNAPSHOT_DIR):
            self._refresh_saved_snapshots_combo()
            self._refresh_snap_insight()
            self.lbl_snap_status.setText(f"Deleted snapshot '{sid}'.")

    def _on_snap_surface(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        _, qg = self._current_snap_joints()
        ap = float(self.sl_syn_aperture.value())
        res = self.studio.snap_human_snapshot_to_surface(
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
            q_hand_grasp=qg,
            aperture=ap,
            active_digits=self._snap_active_digits,
            engagement_level=self._snap_engagement_level,
        )
        self._apply_snap_sliders_from_values(res["rel_xyz"], res["rel_rpy_deg"], None)
        self._snap_custom_q_hand = (res["q_hand_pre_18d"].copy(), res["q_hand_grasp_18d"].copy())
        self._sync_joint_sliders_silent(
            q_arm_7d=res["preview_diag"].get("q_arm_7d"), q_hand_18d=res["q_hand_grasp_18d"]
        )
        self.lbl_snap_status.setText(str(res["status"]))
        self._set_status_text(str(res["status"]))
        self._sync_grabability_hud(res["preview_diag"].get("hud"))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _stop_webcam_worker(self) -> None:
        w = getattr(self, "_webcam_worker", None)
        self._webcam_worker = None
        if w is not None:
            try:
                w.stop()
            except Exception:
                pass
        if hasattr(self, "lbl_snap_cam_status"):
            self.lbl_snap_cam_status.setText("Webcam: Off")
        if hasattr(self, "btn_snap_webcam") and self.btn_snap_webcam.isChecked():
            self.btn_snap_webcam.blockSignals(True)
            self.btn_snap_webcam.setChecked(False)
            self.btn_snap_webcam.setText("Start Webcam")
            self.btn_snap_webcam.blockSignals(False)

    def _on_snap_webcam_toggled(self, checked: bool) -> None:
        if not checked:
            self._stop_webcam_worker()
            return
        try:
            if not _os.path.isfile("models/hand_landmarker.task"):
                raise FileNotFoundError("models/hand_landmarker.task missing")
            from teleop.hand_tracker import HandTrackerWorker

            worker = HandTrackerWorker(camera_source=0, model_path="models/hand_landmarker.task")
            worker.start()
            self._webcam_worker = worker
            self.btn_snap_webcam.setText("Stop Webcam")
            self.lbl_snap_cam_status.setText("Webcam: Live (press Freeze [Space])")
        except Exception as exc:
            self._stop_webcam_worker()
            self.lbl_snap_cam_status.setText(f"Webcam unavailable: {exc}")

    def _on_snap_freeze_webcam(self) -> None:
        w = getattr(self, "_webcam_worker", None)
        if w is None:
            self.lbl_snap_cam_status.setText("Start Webcam first (or pass TrackedHandPose in API).")
            return
        pkt = w.get_latest()
        pose = getattr(pkt, "primary_hand", None)
        if pose is None:
            self.lbl_snap_cam_status.setText("No hand detected yet in webcam frame.")
            return
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        res = self.studio.freeze_webcam_hand_pose(
            pose=pose,
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
            aperture=float(self.sl_syn_aperture.value()),
            active_digits=self._snap_active_digits,
            engagement_level=self._snap_engagement_level,
        )
        self._snap_custom_q_hand = (res["q_hand_pre_18d"].copy(), res["q_hand_grasp_18d"].copy())
        self._snap_source = "webcam_freeze"
        self._sync_joint_sliders_silent(
            q_arm_7d=res["preview_diag"].get("q_arm_7d"), q_hand_18d=res["q_hand_grasp_18d"]
        )
        self.lbl_snap_status.setText(str(res["status"]))
        self.lbl_snap_cam_status.setText(f"Captured webcam hand ({res['retarget_diag']['pinch_distance_m']*1000:.0f}mm pinch)")
        self._sync_grabability_hud(res["preview_diag"].get("hud"))
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _on_snap_test_pick(self) -> None:
        arch = str(self.cmb_snap_archetype.currentData() or "precision_pinch")
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        qp, qg = self._current_snap_joints()
        syns = self._current_snap_synergies()
        name = str(self.txt_snap_name.text() or "").strip() or f"{self.studio.target_shape_label} ({arch})"
        src = str(self._snap_source)
        digs = list(self._snap_active_digits)
        eng = str(self._snap_engagement_level)
        kfs = [dict(k) for k in self._snap_keyframes] if self._snap_keyframes else None
        g_kfi = int(self._snap_grasp_kf_idx)
        imp = float(self.sl_snap_improv.value())
        qa = self._snap_current_q_arm.copy()
        delay = self._step_delay_for_speed()
        sx, sy, spose, sroll, spitch, syaw = self._clean_spawn_pose
        spawn_args = (
            self.cmb_shape.currentText(),
            int(self.spn_seed.value()),
            int(self.spn_clutter.value()),
            self.chk_ovr_phys.isChecked(),
            self.sl_mass.value(),
            self.sl_mu.value(),
            sx,
            sy,
            spose,
            sroll,
            spitch,
            syaw,
        )

        def _work(emit_cb):
            emit_cb({"phase": "Spawning Scene..."})
            spawn_state = self.studio.spawn_scene(*spawn_args)
            emit_cb({"_refresh_only": True})
            snap_res = self.studio.test_and_save_human_snapshot(
                name=name,
                grasp_archetype=arch,
                rel_xyz=rel_xyz,
                rel_rpy_deg=rel_rpy,
                q_hand_pre=qp,
                q_hand_grasp=qg,
                synergies=syns,
                active_digits=digs,
                engagement_level=eng,
                source=src,
                run_physics_test=True,
                save=False,
                on_frame=emit_cb,
                cancel_event=self._cancel_event,
                keyframes=kfs,
                grasp_keyframe_idx=g_kfi,
                improv_level=imp,
                q_arm_7d=qa,
                step_delay_s=delay,
                step_delay_fn=self._step_delay_for_speed,
            )
            return {"spawn_state": spawn_state, "snap_res": snap_res}

        def _done(out: Dict[str, object]) -> None:
            spawn_state = out.get("spawn_state")
            snap_res = out.get("snap_res", {})
            if isinstance(spawn_state, dict):
                self._sync_object_fields(spawn_state, sync_sliders=False)
            self._sync_ab_scene_info()
            self._sync_grabability_hud()
            self._refresh_neural_status_ui()
            self._refresh_snap_insight()
            st = str(snap_res.get("status", "Done"))
            self.lbl_snap_status.setText(st)
            self._set_status_text(st)
            if self._start_timers:
                self.studio.warm_warp_async()

        self._run_async(f"Test Keyframes: {arch}", _work, _done)

    def _on_snap_save(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        arch = str(self.cmb_snap_archetype.currentData() or "precision_pinch")
        rel_xyz, rel_rpy = self._current_snap_rel_pose()
        qp, qg = self._current_snap_joints()
        syns = self._current_snap_synergies()
        name = str(self.txt_snap_name.text() or "").strip() or f"{self.studio.target_shape_label} ({arch})"
        kfs = [dict(k) for k in self._snap_keyframes] if self._snap_keyframes else None
        res = self.studio.test_and_save_human_snapshot(
            name=name,
            grasp_archetype=arch,
            rel_xyz=rel_xyz,
            rel_rpy_deg=rel_rpy,
            q_hand_pre=qp,
            q_hand_grasp=qg,
            synergies=syns,
            active_digits=self._snap_active_digits,
            engagement_level=self._snap_engagement_level,
            source=self._snap_source,
            run_physics_test=False,
            save=True,
            keyframes=kfs,
            grasp_keyframe_idx=int(self._snap_grasp_kf_idx),
            improv_level=0.0,
            q_arm_7d=self._snap_current_q_arm,
        )
        self._refresh_saved_snapshots_combo()
        self._refresh_snap_insight()
        sid = res["snapshot"].snapshot_id
        idx = self.cmb_snap_saved.findData(sid)
        if idx >= 0:
            self.cmb_snap_saved.setCurrentIndex(idx)
        self.lbl_snap_status.setText(str(res["status"]))
        self._set_status_text(str(res["status"]))

    def _on_snap_demogen(self) -> None:
        sid = str(self.cmb_snap_saved.currentData() or "")
        if not sid:
            self._on_snap_save()
            sid = str(self.cmb_snap_saved.currentData() or "")
        if not sid:
            self.lbl_snap_status.setText("Save or select a snapshot first before DemoGen.")
            return
        n_eps = int(self.spn_demogen_count.value())
        imp = float(self.sl_snap_improv.value())

        def _work(emit_cb):
            return self.studio.generate_demogen_vla_episodes(
                snapshot_id=sid,
                num_episodes=n_eps,
                out_dir="data/tinytact_v2_demogen",
                num_clutter=int(self.spn_clutter.value()),
                expanded_workspace=True,
                seed=int(self.spn_seed.value()) + 100,
                improv_level=imp,
                progress_cb=lambda msg: emit_cb({"phase": msg}),
                cancel_event=self._cancel_event,
                on_frame=emit_cb,
            )

        def _done(res: Dict[str, object]) -> None:
            st = str(res["status"])
            self.lbl_snap_status.setText(st)
            self._set_status_text(st)
            self._sync_grabability_hud()
            self._refresh_snap_insight()

        self._run_async(f"DemoGen {n_eps} eps ({sid})", _work, _done)

    def _build_ab_tab(self, tab_ab: QWidget) -> None:
        outer_l = QVBoxLayout(tab_ab)
        outer_l.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer_l.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(2, 2, 4, 6)
        bl.setSpacing(8)

        # ---- Section 1: 3-Era Evolution Scorecard ----
        era_box = QGroupBox("3-Era Evolution Scorecard")
        era_l = QVBoxLayout(era_box)
        era_l.setSpacing(6)

        cards_grid = QGridLayout()
        cards_grid.setSpacing(6)
        self._era_benchmarks_loaded = False
        self._ab_benchmarks = load_three_era_benchmarks()
        eras = self._ab_benchmarks.get("eras", [])
        for idx, er in enumerate(eras[:4]):
            card = QFrame()
            card.setStyleSheet(
                f"QFrame {{ background-color: {er['bg']}; border: 1px solid {er['border']}; border-radius: 6px; }}"
            )
            cl = QVBoxLayout(card)
            cl.setContentsMargins(6, 5, 6, 5)
            cl.setSpacing(2)
            t_lbl = QLabel(str(er["title"]))
            t_lbl.setWordWrap(True)
            t_lbl.setStyleSheet(f"border: none; color: {er['accent']}; font-size: 11px; font-weight: 700;")
            h_lbl = QLabel(str(er["headline"]))
            h_lbl.setWordWrap(True)
            h_lbl.setStyleSheet("border: none; color: #f0f6fc; font-size: 13px; font-weight: 700;")
            s_lbl = QLabel(str(er["sub"]))
            s_lbl.setWordWrap(True)
            s_lbl.setStyleSheet("border: none; color: #c9d1d9; font-size: 10px;")
            cl.addWidget(t_lbl)
            cl.addWidget(h_lbl)
            cl.addWidget(s_lbl)
            cards_grid.addWidget(card, idx // 2, idx % 2)
        era_l.addLayout(cards_grid)

        self.tbl_era_skills = QTableWidget(4, 5)
        self.tbl_era_skills.setHorizontalHeaderLabels(["Skill", "Pre", "Post", "v5 G220", "Δ"])
        self.tbl_era_skills.verticalHeader().setVisible(False)
        self.tbl_era_skills.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_era_skills.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tbl_era_skills.horizontalHeader().setMinimumSectionSize(34)
        self.tbl_era_skills.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_era_skills.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tbl_era_skills.verticalHeader().setDefaultSectionSize(25)
        self.tbl_era_skills.setFixedHeight(134)
        for ri, sk in enumerate(self._ab_benchmarks.get("skills", [])[:4]):
            vals = [
                str(sk["skill"]),
                f"{float(sk['pre_ol_pct']):.1f}%",
                f"{float(sk['post_ol_pct']):.1f}%",
                f"{float(sk['post_v5_pct']):.1f}%",
                f"{float(sk['delta_total_pct']):+.1f}%",
            ]
            for ci, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter if ci > 0 else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                if ci == 4:
                    d_val = float(sk["delta_total_pct"])
                    it.setForeground(QColor("#34d399" if d_val >= 0 else "#f87171"))
                elif ci == 3:
                    it.setForeground(QColor("#7dd3fc"))
                self.tbl_era_skills.setItem(ri, ci, it)
        era_l.addWidget(self.tbl_era_skills)

        row_v = QHBoxLayout()
        self.cmb_era1_video = QComboBox()
        self._make_compact_combo(self.cmb_era1_video, min_chars=10)
        for v in self._ab_benchmarks.get("videos", []):
            self.cmb_era1_video.addItem(str(v["label"]), v)
        row_v.addWidget(self.cmb_era1_video, stretch=1)
        self.btn_play_era1_video = QPushButton("Watch Era-1 Rollout")
        self.btn_play_era1_video.clicked.connect(self._on_era1_play_video)
        self.btn_play_era1_video.setEnabled(self.cmb_era1_video.count() > 0)
        row_v.addWidget(self.btn_play_era1_video)
        era_l.addLayout(row_v)
        bl.addWidget(era_box)

        # ---- Section 2: 17-Object Benchmark Explorer ----
        obj_exp_box = QGroupBox("17-Object Benchmark Explorer")
        oel = QVBoxLayout(obj_exp_box)
        oel.setSpacing(5)

        row_flt = QHBoxLayout()
        row_flt.setSpacing(4)
        self.cmb_obj_filter = QComboBox()
        self._make_compact_combo(self.cmb_obj_filter, min_chars=10)
        self.cmb_obj_filter.addItems(
            ["All 17 Objects", "Bottleneck 8 Objects", "Non-Bottleneck 9 Objects", "Reflex / Post-Fix Wins (Δ > 0)"]
        )
        self.cmb_obj_filter.currentTextChanged.connect(self._populate_era_objects_table)
        row_flt.addWidget(self.cmb_obj_filter, stretch=1)
        self.btn_spawn_era_obj = QPushButton("Spawn Selected")
        self.btn_spawn_era_obj.setToolTip("Spawn Selected Object")
        self.btn_spawn_era_obj.clicked.connect(self._on_spawn_selected_era_obj)
        row_flt.addWidget(self.btn_spawn_era_obj)
        oel.addLayout(row_flt)

        self.tbl_era_objs = QTableWidget(0, 6)
        self.tbl_era_objs.setHorizontalHeaderLabels(["Object", "Grp", "Pre OL", "Post OL", "v5 Gen220", "Net Δ"])
        self.tbl_era_objs.verticalHeader().setVisible(False)
        self.tbl_era_objs.setAlternatingRowColors(True)
        self.tbl_era_objs.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_era_objs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_era_objs.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hdr_o = self.tbl_era_objs.horizontalHeader()
        hdr_o.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for ci in range(1, 6):
            hdr_o.setSectionResizeMode(ci, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_era_objs.setMinimumHeight(175)
        self.tbl_era_objs.cellDoubleClicked.connect(lambda _r, _c: self._on_spawn_selected_era_obj())
        oel.addWidget(self.tbl_era_objs)
        self._populate_era_objects_table()
        bl.addWidget(obj_exp_box)

        # ---- Section 3: Live 3D A/B Comparator ----
        ab_box = QGroupBox("Live 3D A/B Comparator")
        abl = QVBoxLayout(ab_box)
        abl.setSpacing(6)

        row_pre = QHBoxLayout()
        self.cmb_ab_preset = QComboBox()
        self._make_compact_combo(self.cmb_ab_preset, min_chars=10)
        for pre in AB_SHOWCASE_PRESETS:
            self.cmb_ab_preset.addItem(str(pre["label"]), pre)
        self.cmb_ab_preset.currentIndexChanged.connect(self._on_ab_preset_changed)
        row_pre.addWidget(self.cmb_ab_preset, stretch=1)
        self.btn_load_ab_preset = QPushButton("Load Preset")
        self.btn_load_ab_preset.setToolTip("Load Preset Scene")
        self.btn_load_ab_preset.setObjectName("PrimaryBtn")
        self.btn_load_ab_preset.clicked.connect(self._on_ab_load_preset)
        row_pre.addWidget(self.btn_load_ab_preset)
        abl.addLayout(row_pre)

        self.lbl_ab_preset_note = QLabel("")
        self.lbl_ab_preset_note.setObjectName("MutedLabel")
        self.lbl_ab_preset_note.setWordWrap(True)
        self.lbl_ab_preset_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        abl.addWidget(self.lbl_ab_preset_note)

        self.lbl_ab_scene_info = QLabel("Current Scene: --")
        self.lbl_ab_scene_info.setWordWrap(True)
        self.lbl_ab_scene_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_ab_scene_info.setStyleSheet("color: #7dd3fc; font-size: 11px; font-weight: 600;")
        abl.addWidget(self.lbl_ab_scene_info)

        row_arms = QGridLayout()
        row_arms.setSpacing(6)
        row_arms.addWidget(QLabel("Skill"), 0, 0)
        self.cmb_ab_skill = QComboBox()
        self._make_compact_combo(self.cmb_ab_skill, min_chars=7)
        self.cmb_ab_skill.addItems(["pick", "pick+place", "push"])
        row_arms.addWidget(self.cmb_ab_skill, 0, 1)

        row_arms.addWidget(QLabel("System A (Before)"), 1, 0)
        self.cmb_ab_before = QComboBox()
        self._make_compact_combo(self.cmb_ab_before, min_chars=12)
        for entry in self._ab_ckpts:
            self.cmb_ab_before.addItem(str(entry["label"]), entry)
        row_arms.addWidget(self.cmb_ab_before, 1, 1)

        row_arms.addWidget(QLabel("System B (After)"), 2, 0)
        self.cmb_ab_after = QComboBox()
        self._make_compact_combo(self.cmb_ab_after, min_chars=12)
        for entry in self._ab_ckpts:
            self.cmb_ab_after.addItem(str(entry["label"]), entry)
        if self.cmb_ab_after.count() > 1:
            self.cmb_ab_after.setCurrentIndex(1)
        row_arms.addWidget(self.cmb_ab_after, 2, 1)
        row_arms.setColumnStretch(1, 1)
        abl.addLayout(row_arms)

        row_act = QHBoxLayout()
        self.btn_run_ab = QPushButton("Run Live A/B Compare")
        self.btn_run_ab.setObjectName("ExecBtn")
        self.btn_run_ab.clicked.connect(self._on_run_ab_compare)
        row_act.addWidget(self.btn_run_ab, stretch=2)

        self.btn_open_ab_replay = QPushButton("Side-by-Side Replay")
        self.btn_open_ab_replay.setEnabled(False)
        self.btn_open_ab_replay.clicked.connect(self._on_open_ab_replay)
        row_act.addWidget(self.btn_open_ab_replay, stretch=1)
        abl.addLayout(row_act)

        self.lbl_ab_verdict = QLabel("Ready — Load a preset or spawn any object, then click Run Live A/B Compare.")
        self.lbl_ab_verdict.setWordWrap(True)
        self.lbl_ab_verdict.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_ab_verdict.setStyleSheet(
            "background-color: #1c2430; border: 1px solid #2d3b4e; border-radius: 6px; padding: 6px 8px; color: #7dd3fc; font-weight: 600;"
        )
        abl.addWidget(self.lbl_ab_verdict)

        self.tbl_ab_metrics = QTableWidget(7, 4)
        self.tbl_ab_metrics.setHorizontalHeaderLabels(["Metric", "System A (Before)", "System B (After)", "Δ (B - A)"])
        self.tbl_ab_metrics.verticalHeader().setVisible(False)
        self.tbl_ab_metrics.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_ab_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_ab_metrics.verticalHeader().setDefaultSectionSize(25)
        self.tbl_ab_metrics.setFixedHeight(212)
        metric_labels = ["Outcome", "Lift / Peak (cm)", "Push Disp (cm)", "2-Sided / Opp", "Peak Force (N)", "Safety (SC / SH)", "Score / Reflex"]
        for ri, ml in enumerate(metric_labels):
            self.tbl_ab_metrics.setItem(ri, 0, QTableWidgetItem(ml))
            for ci in (1, 2, 3):
                it = QTableWidgetItem("--")
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_ab_metrics.setItem(ri, ci, it)
        abl.addWidget(self.tbl_ab_metrics)

        bl.addWidget(ab_box)
        bl.addStretch(1)
        self._on_ab_preset_changed(0)

    def _populate_era_objects_table(self) -> None:
        if not hasattr(self, "tbl_era_objs"):
            return
        flt = self.cmb_obj_filter.currentText() if hasattr(self, "cmb_obj_filter") else "All 17 Objects"
        rows = []
        for obj in self._ab_benchmarks.get("objects", []):
            is_btl = bool(obj.get("is_bottleneck", False))
            d_net = float(obj.get("delta_v5_vs_pre_ol", 0.0))
            if "Bottleneck 8" in flt and not is_btl:
                continue
            if "Non-Bottleneck" in flt and is_btl:
                continue
            if "Wins" in flt and d_net <= 0.0:
                continue
            rows.append(obj)

        self.tbl_era_objs.setRowCount(len(rows))
        for ri, obj in enumerate(rows):
            grp = "BTL" if obj["is_bottleneck"] else "STD"
            d_net = float(obj["delta_v5_vs_pre_ol"])
            vals = [
                str(obj["canonical"]),
                grp,
                f"{float(obj['pre_ol_pct']):.0f}%",
                f"{float(obj['post_ol_pct']):.0f}%",
                f"{float(obj['post_v5_pct']):.0f}%",
                f"{d_net:+.0f}%",
            ]
            for ci, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setData(Qt.ItemDataRole.UserRole, obj)
                if ci > 0:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if ci == 1:
                    it.setForeground(QColor("#fbbf24" if grp == "BTL" else "#8b949e"))
                elif ci == 5:
                    it.setForeground(QColor("#34d399" if d_net > 0 else ("#f87171" if d_net < 0 else "#8b949e")))
                self.tbl_era_objs.setItem(ri, ci, it)
        if rows:
            self.tbl_era_objs.selectRow(0)

    def _on_era1_play_video(self) -> None:
        data = self.cmb_era1_video.currentData()
        if not isinstance(data, dict):
            return
        path = str(data.get("path", ""))
        if not path or not _os.path.isfile(path):
            self.lbl_status.setText(f"Era-1 video missing: {path}")
            return
        dlg = VideoPreviewDialog(
            path,
            title=str(data.get("label", "Era 1 Video")),
            summary=str(data.get("summary", "")),
            parent=self,
        )
        dlg.exec()

    def _spawn_choice_for_ab(self, choice: str, seed: int = 42, clutter: int = 0, ovr: bool = False,
                             mass: float = 0.20, mu: float = 0.65, x: float = 0.23, y: float = 0.0,
                             pose: str = "Upright (0, 0, yaw)", roll: float = 0.0, pitch: float = 0.0,
                             yaw: float = 0.0, skill: Optional[str] = None) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.cmb_shape.setCurrentText(choice)
        self.spn_seed.setValue(int(seed))
        self.spn_clutter.setValue(int(clutter))
        self.chk_ovr_phys.setChecked(bool(ovr))
        self.sl_mass.set_value(float(mass), emit=False)
        self.sl_mu.set_value(float(mu), emit=False)
        self.sl_x.set_value(float(x), emit=False)
        self.sl_y.set_value(float(y), emit=False)
        self.cmb_pose.setCurrentText(str(pose))
        self.sl_roll.set_value(float(roll), emit=False)
        self.sl_pitch.set_value(float(pitch), emit=False)
        self.sl_yaw.set_value(float(yaw), emit=False)
        if skill and hasattr(self, "cmb_ab_skill"):
            self.cmb_ab_skill.setCurrentText(skill)

        args = (choice, int(seed), int(clutter), bool(ovr), float(mass), float(mu),
                float(x), float(y), str(pose), float(roll), float(pitch), float(yaw))

        def _done(res):
            self.tbl_cands.setRowCount(0)
            self._sync_object_fields(res, sync_sliders=True)
            self._sync_grabability_hud()
            self._sync_ab_scene_info()
            self._sync_head_camera_ui()
            if self._start_timers:
                self.studio.warm_warp_async()

        self._run_async(f"Spawning {choice}...", lambda _cb: self.studio.spawn_scene(*args), _done)

    def _on_spawn_selected_era_obj(self) -> None:
        row = self.tbl_era_objs.currentRow()
        if row < 0:
            return
        it = self.tbl_era_objs.item(row, 0)
        obj = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
        canonical = str(obj["canonical"]) if isinstance(obj, dict) else str(it.text())
        choice = canonical_to_object_choice(canonical)
        self._spawn_choice_for_ab(choice, seed=42, clutter=0)

    def _on_ab_preset_changed(self, _idx: int) -> None:
        if not hasattr(self, "cmb_ab_preset"):
            return
        pre = self.cmb_ab_preset.currentData()
        if not isinstance(pre, dict):
            return
        self.lbl_ab_preset_note.setText(str(pre.get("note", "")))
        if hasattr(self, "cmb_ab_skill"):
            self.cmb_ab_skill.setCurrentText(str(pre.get("skill", "pick")))
        b_id = str(pre.get("before_id", "open_loop"))
        a_id = str(pre.get("after_id", "m4_l4_v5_gen220"))
        for cmb, target_id in ((self.cmb_ab_before, b_id), (self.cmb_ab_after, a_id)):
            for i in range(cmb.count()):
                d = cmb.itemData(i)
                if isinstance(d, dict) and str(d.get("id")) == target_id:
                    cmb.setCurrentIndex(i)
                    break

    def _on_ab_load_preset(self) -> None:
        pre = self.cmb_ab_preset.currentData()
        if not isinstance(pre, dict):
            return
        self._spawn_choice_for_ab(
            str(pre["shape"]),
            seed=int(pre["seed"]),
            clutter=int(pre["clutter"]),
            ovr=bool(pre["ovr_phys"]),
            mass=float(pre["mass"]),
            mu=float(pre["mu"]),
            x=float(pre["x"]),
            y=float(pre["y"]),
            pose=str(pre["pose"]),
            roll=float(pre["roll"]),
            pitch=float(pre["pitch"]),
            yaw=float(pre["yaw"]),
            skill=str(pre["skill"]),
        )

    def _on_run_ab_compare(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        entry_a = self.cmb_ab_before.currentData() or {}
        entry_b = self.cmb_ab_after.currentData() or {}
        skill = self.cmb_ab_skill.currentText()
        ang = float(self.sl_push_ang.value()) if hasattr(self, "sl_push_ang") else 90.0
        dist = float(self.sl_push_dist.value()) if hasattr(self, "sl_push_dist") else 0.10
        posture = self.cmb_push_posture.currentText() if hasattr(self, "cmb_push_posture") else "auto"
        px = float(self.sl_px.value()) if hasattr(self, "sl_px") else -0.125
        py = float(self.sl_py.value()) if hasattr(self, "sl_py") else 0.0
        pz = float(self.sl_pz.value()) if hasattr(self, "sl_pz") else -0.05
        pclr = float(self.sl_pclr.value()) if hasattr(self, "sl_pclr") else 0.11

        self.lbl_ab_verdict.setText(
            f"Running live A/B on '{self.studio.target_shape_label}' ({skill.upper()}) — A then B on identical snapshot..."
        )
        self.btn_open_ab_replay.setEnabled(False)

        def _job(cb):
            return self.studio.run_ab_comparison(
                skill=skill,
                before_ckpt=entry_a.get("path"),
                after_ckpt=entry_b.get("path"),
                before_label=str(entry_a.get("short") or entry_a.get("label") or "Before"),
                after_label=str(entry_b.get("short") or entry_b.get("label") or "After"),
                cand_choice=self._selected_cand_str(),
                place_x=px,
                place_y=py,
                place_z=pz,
                place_clearance=pclr,
                angle_deg=ang,
                distance_m=dist,
                posture_mode=posture,
                on_frame=cb,
                cancel_event=self._cancel_event,
                capture_replay_frames=True,
                step_delay_fn=self._step_delay_for_speed,
            )

        def _done(res):
            if not isinstance(res, dict):
                return
            self._apply_ab_result_ui(res)
            self._sync_live_pose_ui()
            self._sync_brain_badge()

        self._run_async("LIVE A/B COMPARE", _job, _done)

    def _apply_ab_result_ui(self, res: Dict[str, object]) -> None:
        self._ab_last_result = res
        arm_a = res.get("before", {}) if isinstance(res.get("before"), dict) else {}
        arm_b = res.get("after", {}) if isinstance(res.get("after"), dict) else {}
        deltas = res.get("deltas", {}) if isinstance(res.get("deltas"), dict) else {}
        winner = str(res.get("winner", "tie"))
        verdict = str(res.get("verdict_text", "--"))
        v_col = "#34d399" if winner == "after" else ("#f87171" if winner == "before" else "#fbbf24")
        v_bg = "#0f2920" if winner == "after" else ("#281518" if winner == "before" else "#282011")
        self.lbl_ab_verdict.setText(f"{verdict}  ({float(res.get('elapsed_s', 0.0)):.1f}s)")
        self.lbl_ab_verdict.setStyleSheet(
            f"background-color: {v_bg}; border: 1px solid {v_col}; border-radius: 6px; padding: 6px 8px; color: {v_col}; font-weight: 700;"
        )

        def _outcome(arm: Dict[str, object]) -> str:
            if arm.get("cancelled"):
                return "CANCEL"
            if arm.get("fake_lift"):
                return "FAIL (1F Cheat)"
            return "PASS" if arm.get("passed") else "FAIL"

        rows = [
            (_outcome(arm_a), _outcome(arm_b), "B Fixed!" if (arm_b.get("passed") and not arm_a.get("passed")) else ("Equal" if arm_a.get("passed") == arm_b.get("passed") else "A Only")),
            (f"{float(arm_a.get('lift_cm', 0.0)):+.1f} / {float(arm_a.get('peak_cm', 0.0)):.1f}", f"{float(arm_b.get('lift_cm', 0.0)):+.1f} / {float(arm_b.get('peak_cm', 0.0)):.1f}", f"{float(deltas.get('lift_cm', 0.0)):+.1f} cm"),
            (f"{float(arm_a.get('disp_cm', 0.0)):.1f}", f"{float(arm_b.get('disp_cm', 0.0)):.1f}", f"{float(deltas.get('disp_cm', 0.0)):+.1f} cm"),
            (f"{'YES' if arm_a.get('final_two_sided') else 'NO'} / {float(arm_a.get('opp_deg', 0.0)):.0f}°", f"{'YES' if arm_b.get('final_two_sided') else 'NO'} / {float(arm_b.get('opp_deg', 0.0)):.0f}°", f"{float(deltas.get('opp_deg', 0.0)):+.0f}°"),
            (f"{float(arm_a.get('max_force_N', 0.0)):.1f}", f"{float(arm_b.get('max_force_N', 0.0)):.1f}", f"{float(deltas.get('max_force_N', 0.0)):+.1f} N"),
            (f"{int(arm_a.get('sc', 0))} / {int(arm_a.get('sh', 0))}", f"{int(arm_b.get('sc', 0))} / {int(arm_b.get('sh', 0))}", f"{int(deltas.get('sc', 0)):+d} SC"),
            (f"{float(arm_a.get('score', 0.0)):.2f} ({'ON' if arm_a.get('neural_reflex_used') else 'OFF'})", f"{float(arm_b.get('score', 0.0)):.2f} ({'ON' if arm_b.get('neural_reflex_used') else 'OFF'})", f"{float(deltas.get('score', 0.0)):+.2f}"),
        ]
        for ri, (va, vb, vd) in enumerate(rows):
            for ci, txt in ((1, va), (2, vb), (3, vd)):
                it = self.tbl_ab_metrics.item(ri, ci)
                if it is None:
                    it = QTableWidgetItem(txt)
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.tbl_ab_metrics.setItem(ri, ci, it)
                else:
                    it.setText(txt)
        has_frames = bool(arm_a.get("frames") or arm_b.get("frames"))
        self.btn_open_ab_replay.setEnabled(has_frames and not bool(res.get("cancelled", False)))
        self.lbl_status.setText(verdict)

    def _on_open_ab_replay(self) -> None:
        if not isinstance(self._ab_last_result, dict):
            return
        dlg = SideBySideReplayDialog(self._ab_last_result, parent=self)
        dlg.exec()

    def _on_brain_ckpt_changed(self, _idx: int) -> None:
        if not hasattr(self, "cmb_brain_ckpt"):
            return
        entry = self.cmb_brain_ckpt.currentData()
        if not isinstance(entry, dict):
            return
        if bool(entry.get("is_open_loop", False)) or not entry.get("path"):
            st = self.studio.set_neural_reflex_options(enabled=False)
            self.chk_neural_reflex.blockSignals(True)
            self.chk_neural_reflex.setChecked(False)
            self.chk_neural_reflex.blockSignals(False)
            self.lbl_status.setText("Switched brain mode -> Era 2 Open-Loop Physics (Neural Reflex OFF).")
        else:
            st = self.studio.reload_neural_checkpoint(str(entry["path"]))
            ok = bool(st.get("loaded", False) and st.get("enabled", False))
            self.chk_neural_reflex.blockSignals(True)
            self.chk_neural_reflex.setChecked(ok)
            self.chk_neural_reflex.blockSignals(False)
            self.lbl_status.setText(
                f"Loaded brain checkpoint: {entry['short']} (gen={st.get('generation', '--')})"
                if ok
                else f"Failed to load checkpoint: {entry['path']}"
            )
        if hasattr(self, "_refresh_neural_status_ui"):
            self._refresh_neural_status_ui()
        self._sync_brain_badge()

    def _sync_brain_badge(self) -> None:
        ckpt_abs = _os.path.abspath(str(getattr(self.studio, "eggroll_ckpt_path", "") or ""))
        enabled = bool(getattr(self.studio, "neural_reflex_enabled", False))
        key = (ckpt_abs, enabled)
        self._last_brain_badge_key = key
        short_name = "Open-Loop (OFF)"
        matched_idx = 0
        for i, entry in enumerate(self._ab_ckpts):
            ep = entry.get("path")
            if enabled and ep and _os.path.abspath(str(ep)) == ckpt_abs:
                short_name = str(entry["short"])
                matched_idx = i
                break
        if hasattr(self, "cmb_brain_ckpt"):
            target_idx = matched_idx if enabled else 0
            if self.cmb_brain_ckpt.currentIndex() != target_idx:
                self.cmb_brain_ckpt.blockSignals(True)
                self.cmb_brain_ckpt.setCurrentIndex(target_idx)
                self.cmb_brain_ckpt.blockSignals(False)
        if hasattr(self, "lbl_brain_pill"):
            if enabled:
                if short_name == "Open-Loop (OFF)":
                    short_name = _os.path.basename(ckpt_abs)
                self.lbl_brain_pill.setText(f"Brain: {short_name} (ON)")
                self.lbl_brain_pill.setStyleSheet(
                    "background-color: #0f2920; border: 1px solid #10b981; border-radius: 6px; padding: 4px 10px; color: #34d399; font-weight: 600;"
                )
            else:
                self.lbl_brain_pill.setText("Brain: Open-Loop (OFF)")
                self.lbl_brain_pill.setStyleSheet(
                    "background-color: #21262d; border: 1px solid #d97706; border-radius: 6px; padding: 4px 10px; color: #fbbf24; font-weight: 600;"
                )

    def _sync_ab_scene_info(self) -> None:
        if not hasattr(self, "lbl_ab_scene_info"):
            return
        pose = self.studio.get_live_target_pose()
        px = float(pose.get("x", 0.0))
        py = float(pose.get("y", 0.0))
        yaw = float(pose.get("yaw_deg", 0.0))
        self._last_ab_scene_key = (str(self.studio.target_shape_label), round(px, 3), round(py, 3), round(yaw, 1))
        self.lbl_ab_scene_info.setText(
            f"Current Scene: {self.studio.target_shape_label} @ [{px:.2f}, {py:.2f}], yaw={yaw:.0f}°"
        )

    def _sync_exec_replay_ui(self) -> None:
        if not hasattr(self, "btn_replay_exec"):
            return
        info = self.studio.get_exec_replay_info()
        avail = bool(info.get("available", False))
        active = bool(info.get("active", False))
        n_tot = int(info.get("total_frames", 0))
        f_i = int(info.get("frame_idx", 0))
        running_worker = self._worker is not None and self._worker.isRunning()
        self.btn_replay_exec.setEnabled((not running_worker) and avail)
        if avail and n_tot > 0:
            self.btn_replay_exec.setToolTip(
                f"Replay '{info.get('label', 'Execution')}' ({n_tot} frames) from Reset State [Shortcut: P]"
            )
        else:
            self.btn_replay_exec.setToolTip(
                "Replay last executed movement in 3D from reset state to final state (Shortcut: P)"
            )
        if hasattr(self, "replay_bar"):
            self.replay_bar.setVisible(active and avail)
        if hasattr(self, "sl_replay_frame"):
            self.sl_replay_frame.blockSignals(True)
            self.sl_replay_frame.setRange(0, max(0, n_tot - 1))
            self.sl_replay_frame.setValue(max(0, min(f_i, max(0, n_tot - 1))))
            self.sl_replay_frame.blockSignals(False)
        if hasattr(self, "lbl_replay_info"):
            self.lbl_replay_info.setText(f"{f_i + 1} / {n_tot}" if n_tot > 0 else "0 / 0")

    def _apply_exec_replay_res(self, res: Dict[str, object]) -> None:
        n_tot = int(res.get("total_frames", 0))
        f_i = int(res.get("frame_idx", 0))
        telem = res.get("telem")
        if isinstance(telem, dict) and telem:
            self._on_telemetry(telem)
        if hasattr(self, "replay_bar"):
            self.replay_bar.setVisible(bool(res.get("active", False)) and n_tot > 1)
        if hasattr(self, "sl_replay_frame"):
            self.sl_replay_frame.blockSignals(True)
            self.sl_replay_frame.setRange(0, max(0, n_tot - 1))
            self.sl_replay_frame.setValue(max(0, min(f_i, max(0, n_tot - 1))))
            self.sl_replay_frame.blockSignals(False)
        if hasattr(self, "lbl_replay_info"):
            self.lbl_replay_info.setText(f"{f_i + 1} / {n_tot}" if n_tot > 0 else "0 / 0")
        self._viewport_dirty = True
        self._update_mode_badge_from_state()

    def _stop_exec_replay(self, exit_mode: bool = False) -> None:
        if hasattr(self, "_exec_replay_timer") and self._exec_replay_timer.isActive():
            self._exec_replay_timer.stop()
        if hasattr(self, "btn_replay_play"):
            self.btn_replay_play.blockSignals(True)
            self.btn_replay_play.setChecked(False)
            self.btn_replay_play.setText("Play")
            self.btn_replay_play.blockSignals(False)
        if exit_mode and getattr(self.studio, "replay_active", False):
            self.studio.exit_exec_replay()
            if hasattr(self, "replay_bar"):
                self.replay_bar.setVisible(False)
            self._viewport_dirty = True
            self._update_mode_badge_from_state()

    def _on_replay_last_exec(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        info = self.studio.get_exec_replay_info()
        if not bool(info.get("available", False)):
            self._set_status_text("No executed movement recorded yet — run Pick, Place, or Push first.")
            return
        self._stop_traj_playback()
        self.studio.exit_preview()
        self._exec_replay_pos_f = 0.0
        res = self.studio.set_exec_replay_frame(0.0)
        self._apply_exec_replay_res(res)
        self.lbl_status.setText(f"Replaying: {info.get('label', 'Execution')} ({info.get('total_frames', 0)} frames)")
        self.btn_replay_play.setChecked(True)

    def _on_replay_restart(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_exec_replay(exit_mode=False)
        self._exec_replay_pos_f = 0.0
        res = self.studio.set_exec_replay_frame(0.0)
        self._apply_exec_replay_res(res)

    def _step_exec_replay(self, delta: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_exec_replay(exit_mode=False)
        info = self.studio.get_exec_replay_info()
        n_tot = int(info.get("total_frames", 0))
        if n_tot <= 0:
            return
        cur = int(round(self._exec_replay_pos_f)) if self.studio.replay_active else 0
        nxt = max(0, min(cur + int(delta), n_tot - 1))
        self._exec_replay_pos_f = float(nxt)
        res = self.studio.set_exec_replay_frame(self._exec_replay_pos_f)
        self._apply_exec_replay_res(res)

    def _on_replay_slider_changed(self, val: int) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._stop_exec_replay(exit_mode=False)
        self._exec_replay_pos_f = float(int(val))
        res = self.studio.set_exec_replay_frame(self._exec_replay_pos_f)
        self._apply_exec_replay_res(res)

    def _on_toggle_exec_replay_play(self, checked: bool) -> None:
        if checked:
            if self._worker is not None and self._worker.isRunning():
                self._stop_exec_replay(exit_mode=False)
                return
            info = self.studio.get_exec_replay_info()
            n_tot = int(info.get("total_frames", 0))
            if n_tot <= 1:
                self._stop_exec_replay(exit_mode=False)
                return
            if not self.studio.replay_active or self._exec_replay_pos_f >= float(n_tot - 1) - 1e-3:
                self._exec_replay_pos_f = 0.0
                res = self.studio.set_exec_replay_frame(0.0)
                self._apply_exec_replay_res(res)
            self._exec_replay_last_ts = time.perf_counter()
            self.btn_replay_play.setText("Pause")
            self._exec_replay_timer.start()
        else:
            self._stop_exec_replay(exit_mode=False)

    def _on_exec_replay_tick(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._stop_exec_replay(exit_mode=True)
            return
        info = self.studio.get_exec_replay_info()
        n_tot = int(info.get("total_frames", 0))
        if n_tot <= 1:
            self._stop_exec_replay(exit_mode=False)
            return
        now = time.perf_counter()
        dt = min(0.10, max(0.005, now - self._exec_replay_last_ts))
        self._exec_replay_last_ts = now
        mult = self._speed_multiplier()
        step_f = 5.0 if mult is None else (dt * 50.0 * mult)
        self._exec_replay_pos_f = min(float(n_tot - 1), self._exec_replay_pos_f + step_f)
        res = self.studio.set_exec_replay_frame(self._exec_replay_pos_f)
        self._apply_exec_replay_res(res)
        if self._exec_replay_pos_f >= float(n_tot - 1) - 1e-4:
            self._stop_exec_replay(exit_mode=False)

    def _on_render_tick(self) -> None:
        self._refresh_log_panel()
        running_worker = self._worker is not None and self._worker.isRunning()
        b_key = (
            _os.path.abspath(str(getattr(self.studio, "eggroll_ckpt_path", "") or "")),
            bool(getattr(self.studio, "neural_reflex_enabled", False)),
        )
        if b_key != self._last_brain_badge_key:
            self._sync_brain_badge()
        if running_worker != self._last_worker_busy:
            self._last_worker_busy = running_worker
            for w_name in ("btn_run_ab", "btn_load_ab_preset", "btn_spawn_era_obj", "cmb_brain_ckpt"):
                w = getattr(self, w_name, None)
                if w is not None:
                    w.setEnabled(not running_worker)
        if self._webcam_worker is not None and self.tabs.currentIndex() == getattr(self, "_snap_tab_idx", -1):
            self._snap_cam_counter = (self._snap_cam_counter + 1) % 3
            if self._snap_cam_counter == 0:
                try:
                    pkt = self._webcam_worker.get_latest()
                    if getattr(pkt, "primary_hand", None) is not None:
                        p = pkt.primary_hand
                        self.lbl_snap_cam_status.setText(
                            f"Webcam: Live ({pkt.fps:.0f}fps | curl={p.avg_curl_norm:.2f} | pinch={p.pinch_distance_m*1000:.0f}mm)"
                        )
                except Exception:
                    pass
        if (
            self.btn_live_phys.isChecked()
            and (not running_worker)
            and (not self.studio.preview_active)
            and (not getattr(self.studio, "replay_active", False))
        ):
            telem = self.studio.step_live_physics(num_steps=4)
            if telem:
                self._on_telemetry(telem)
            self._viewport_dirty = True

        if not (self._viewport_dirty or self.btn_live_phys.isChecked()):
            return
        self._viewport_dirty = False

        w, h = self.viewport.desired_render_size()
        try:
            rgb = self.studio.render_live_viewport(w, h, non_blocking=running_worker)
            if rgb is None:
                self._viewport_dirty = True
                return
            self.viewport.refresh_frame(rgb)
            self._pip_counter = (self._pip_counter + 1) % 3
            pips_needed = (not self.telem_frame.isHidden()) and (
                (not self.pane_wrist_cam.isHidden()) or (not self.pane_head_cam.isHidden())
            )
            if pips_needed and (self._pip_counter == 0 or not running_worker):
                pips = self.studio.render_pip_views(non_blocking=running_worker)
                if pips is not None:
                    wr, hd = pips
                    self._set_pip_pixmap(self.lbl_wrist_pip, wr)
                    self._set_pip_pixmap(self.lbl_head_pip, hd)
            self._sync_grabability_hud()
        except Exception as exc:
            log_exception(
                "desktop.render",
                "RENDER_TICK_ERROR",
                exc,
                level=logging.WARNING,
                rate_limit_key="render_tick",
                min_interval_s=5.0,
            )

    def closeEvent(self, event) -> None:
        self._stop_webcam_worker()
        self._stop_traj_playback()
        self._stop_exec_replay(exit_mode=False)
        self._render_timer.stop()
        self._snap_preview_timer.stop()
        self._snap_metrics_timer.stop()
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        for th in list(self._active_threads):
            if th.isRunning():
                th.wait(3000)
        super().closeEvent(event)


def launch_desktop_gui(shape: str = "dumbbell", seed: int = 42, clutter: int = 1, log_level: Optional[str] = None) -> None:
    init_logging(app_name="desktop_studio", console_level=log_level)
    app = QApplication.instance() or QApplication(sys.argv)
    install_qt_message_handler()
    studio = PhysicsGraspStudio(show_viewer=False)
    try:
        init_state = studio.spawn_scene(shape_choice=shape, seed=seed, num_clutter=clutter)
        win = PhysicsGraspDesktopWindow(studio, init_state, start_timers=True)
        win.show()
        print("\n============================================================")
        print("  DexGraspVLA Integrated Physics Grasp Studio Ready (Qt 6)")
        print("  Controls: LMB Orbit | RMB Pan | Scroll Zoom | Dbl-Click Focus")
        print("============================================================\n")
        app.exec()
    finally:
        studio.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="DexGraspVLA Integrated PySide6 Physics Grasp Studio")
    parser.add_argument("--shape", type=str, default="dumbbell")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clutter", type=int, default=1)
    parser.add_argument("--log-level", type=str, default=None, help="Console log level (DEBUG, INFO, WARNING)")
    args = parser.parse_args()
    launch_desktop_gui(shape=args.shape, seed=args.seed, clutter=args.clutter, log_level=args.log_level)


if __name__ == "__main__":
    main()
