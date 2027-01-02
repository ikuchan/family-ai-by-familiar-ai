"""PySide6 GUI for familiar-ai — Soft Daylight theme.

Provides a native desktop window with:
- Scrollable conversation log with styled HTML-like bubbles (ChatLog)
- Live streaming text display with blinking cursor (StreamLabel)
- Camera image viewer (CameraView)
- 状態パネル: 気分 PAD（MoodPanel）・drive5（DrivePanel）・在席・顔ぶれ・話者（PresencePanel）
- Pill-shaped text input with circular send button
- Settings dialog (⚙) for .env configuration

Launch via:
    uv run familiar --gui

or via run-gui.sh
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import html as _html
import logging
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

try:
    import qasync
    from PySide6.QtCore import QEasingCurve, QEvent, QPropertyAnimation, QSize, Qt, QTimer
    from PySide6.QtGui import QIcon, QImage, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSplitter,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )

    _QT_AVAILABLE = True
except ImportError:
    _QT_AVAILABLE = False
    qasync = None  # type: ignore[assignment]

    class _QtMeta(type):
        def __getattr__(cls, name: str) -> object:
            return lambda *a, **kw: None

    class _QtBase(metaclass=_QtMeta):  # type: ignore[no-redef]
        def __init__(self, *a: object, **kw: object) -> None: ...
        def __init_subclass__(cls, **kw: object) -> None: ...

    QScrollArea = QWidget = QLabel = QMainWindow = QDialog = _QtBase  # type: ignore[misc,assignment]
    QApplication = QComboBox = QDialogButtonBox = QFormLayout = _QtBase  # type: ignore[misc,assignment]
    QHBoxLayout = QLineEdit = QMessageBox = QProgressBar = _QtBase  # type: ignore[misc,assignment]
    QPushButton = QSizePolicy = QSplitter = QTabWidget = QVBoxLayout = _QtBase  # type: ignore[misc,assignment]

    class _QtCallable:  # type: ignore[no-redef]
        """Callable stub for Qt symbols used as class-level constants."""

        def __init__(self, *a: object, **kw: object) -> None: ...
        def __call__(self, *a: object, **kw: object) -> "_QtCallable":
            return _QtCallable()

        def __getattr__(self, name: str) -> "_QtCallable":
            return _QtCallable()

    QEasingCurve = QPropertyAnimation = QSize = Qt = QTimer = _QtCallable()  # type: ignore[misc,assignment]
    QIcon = QImage = QPixmap = _QtCallable()  # type: ignore[misc,assignment]

from . import __version__
from ._i18n import _t
from .core import parsing
from .core.aio import wait_within
from .core.redact import chars
from .core.stall_watch import StallWatch
from .core.wake_window import KeyText
from .errors import FatalStartupError, check_embedding_fatal
from ._ui_helpers import (
    IDLE_CHECK_INTERVAL,
    clean_spoken_text,
    format_action,
    format_chat_log_line,
)
from .bootstrap import settings_env_path
from .diagnostics import (
    build_gui_diagnostics,
    format_gui_diagnostics,
    test_backend_connection,
    test_camera_connection_from_config,
    test_realtime_stt_connection_from_config,
)
from .env_reload import reload_env
from .realtime_stt_session import create_realtime_stt_controller
from .settings_schema import (
    SECTION_LABELS,
    SetupConfig,
    SettingField,
    iter_setting_fields,
    sections_for_mode,
    setup_config_from_agent_config,
    validate_setup_config,
)
from .setup import save_setup_config

if TYPE_CHECKING:
    from familiar_agent.agent import EmbodiedAgent
    from familiar_agent.config import AgentConfig
    from familiar_agent.core.drive_dynamics import DriveFiring
    from familiar_agent.drive_register import AiDrivers
    from familiar_agent.realtime_stt_session import RealtimeSttController

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

_BG_BASE = "#f8fbff"
_BG_SURFACE = "#ffffff"
_BG_CARD = "#ffffff"
_BG_ELEVATED = "#fff8fc"
_BG_HOVER = "rgba(255, 167, 190, 0.16)"
_ACCENT = "#ff8db1"
_ACCENT_DEEP = "#ff6e9d"
_ACCENT_DIM = "#ffd7e7"
_TEXT_PRIMARY = "#342c44"
_TEXT_SECONDARY = "#7f7394"
_BORDER = "rgba(255, 169, 192, 0.42)"
_BUBBLE_USER_BG = "#ffe9f3"
_BUBBLE_AGENT_BG = "#ffffff"
_BUBBLE_TOOL_BG = "#eef6ff"
_UI_FONT_STACK = (
    "'Noto Sans CJK JP', 'Yu Gothic UI', 'Hiragino Sans', 'Meiryo', 'Segoe UI', sans-serif"
)
_MONO_FONT_STACK = "'Cascadia Mono', 'Consolas', 'Courier New', monospace"
_FONT_SCALE = 1.9
_SPEAKER_PREFIX_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)", re.DOTALL)

_DESIRE_COLORS: dict[str, str] = {
    "look_around": "#57b8ff",
    "explore": "#5ea1ff",
    "browse_curiosity": "#58c5b7",
    "curiosity": "#3ecfcf",
    "greet_companion": "#ffb35f",
    "worry_companion": "#ff6b73",
    "share_memory": "#c17aff",
    "attachment": "#ff7ea3",
    "care": "#ff9e7a",
    "repair": "#7adcff",
    "play": "#a2e57a",
    "reflect": "#b09aff",
    "consolidate": "#9abfff",
    "rest": "#8a94a6",
    "self_protect": "#ff8c8c",
}

# Flush streamed text at most this often (ms)
_STREAM_FLUSH_INTERVAL_MS = 50
_GUI_LOOP_LAG_CHECK_SEC = 1.0
_GUI_LOOP_LAG_WARN_SEC = 0.35
_GUI_QUEUE_WARN_SIZE = 20
_GUI_LOOK_PREVIEW_FPS = 8
_GUI_LOOK_PREVIEW_MIN_SEC = 0.8
_GUI_LOOK_PREVIEW_MAX_SEC = 2.0
_GUI_LOOK_PREVIEW_GRACE_SEC = 0.3
_GUI_LOOK_PREVIEW_READ_TIMEOUT_SEC = 0.35


class _IMEAwareScrollArea(QScrollArea):
    """QScrollArea that correctly routes IBus/IME events.

    Standard QScrollArea intercepts InputMethod events at the viewport level,
    breaking the Zenkaku/Hankaku key on Linux with IBus.  This subclass lets
    those events pass through without consuming them, and marks the viewport as
    IME-capable so the platform input context is properly attached.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        try:
            self.viewport().setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
        except Exception:
            pass

    def viewportEvent(self, event: Any) -> bool:
        try:
            if event.type() in (QEvent.Type.InputMethod, QEvent.Type.InputMethodQuery):
                return False  # let the focused child handle IME events
        except Exception:
            pass
        return super().viewportEvent(event)  # type: ignore[return-value]


_APP_ICON_ENV = "FAMILIAR_APP_ICON"


def _runtime_base_dir() -> Path:
    """Return runtime base dir (frozen exe dir for PyInstaller builds, else cwd)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def resolve_app_icon_path() -> Path | None:
    """Find app icon: env override → exe dir → assets/ fallback."""
    base_dir = _runtime_base_dir()
    env_icon = (os.environ.get(_APP_ICON_ENV, "") or "").strip()
    candidates: list[Path] = []
    if env_icon:
        p = Path(env_icon)
        candidates.append(p if p.is_absolute() else base_dir / p)
    candidates.extend(
        [
            base_dir / "app.ico",
            Path(__file__).resolve().parents[2] / "assets" / "app.ico",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    return None


def _px(size: int) -> int:
    """Scale font-size in px for large readable UI."""
    return max(1, int(round(size * _FONT_SCALE)))


# Resolve .env path once for settings / setup flows.
_ENV_PATH: Path = settings_env_path()  # 設定画面が書く先は素の .env（環-n）


# ---------------------------------------------------------------------------
# Global stylesheet
# ---------------------------------------------------------------------------


def _apply_global_style(app: QApplication) -> None:
    """Apply the Soft Daylight stylesheet to the whole application."""
    app.setStyleSheet(
        f"""
        QWidget {{
            color: {_TEXT_PRIMARY};
            font-family: {_UI_FONT_STACK};
            font-size: {_px(13)}px;
        }}
        QMainWindow {{
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #fefeff, stop:1 {_BG_BASE});
        }}
        QDialog {{
            background: {_BG_SURFACE};
            border: 1px solid {_BORDER};
            border-radius: 20px;
        }}
        QLabel {{ color: {_TEXT_PRIMARY}; }}

        /* Scrollbar — soft rounded */
        QScrollBar:vertical {{
            background: transparent; width: 6px; border-radius: 3px;
        }}
        QScrollBar::handle:vertical {{
            background: rgba(127,115,148,0.34); border-radius: 3px; min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{ background: rgba(255,141,177,0.72); }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

        /* Inputs */
        QLineEdit {{
            background: {_BG_SURFACE}; color: {_TEXT_PRIMARY};
            border: 1px solid {_BORDER}; border-radius: 15px; padding: 10px 14px;
            selection-background-color: {_ACCENT_DIM};
        }}
        QLineEdit:focus {{
            border-color: {_ACCENT};
            background: #fffaff;
        }}

        /* Buttons */
        QPushButton {{
            background: #fff4fa; color: {_TEXT_PRIMARY};
            border: 1px solid {_BORDER}; border-radius: 16px; padding: 10px 18px;
        }}
        QPushButton:hover {{ background: #ffe8f2; border-color: rgba(255,141,177,0.75); }}
        QPushButton:pressed {{ background: #ffdfea; }}
        QPushButton:disabled {{
            background: #f7f3f8; color: {_TEXT_SECONDARY};
            border-color: rgba(127,115,148,0.20);
        }}

        /* ComboBox */
        QComboBox {{
            background: {_BG_SURFACE}; color: {_TEXT_PRIMARY};
            border: 1px solid {_BORDER}; border-radius: 15px; padding: 10px 14px;
        }}
        QComboBox::drop-down {{ border: none; padding-right: 8px; }}
        QComboBox QAbstractItemView {{
            background: {_BG_CARD}; color: {_TEXT_PRIMARY};
            selection-background-color: #ffe1ee;
            border: 1px solid {_BORDER};
        }}

        /* Tabs */
        QTabWidget::pane {{
            border: 1px solid {_BORDER}; background: {_BG_SURFACE}; top: -1px;
            border-radius: 16px;
        }}
        QTabBar::tab {{
            background: #fff7fc; color: {_TEXT_SECONDARY};
            padding: 10px 22px; border-radius: 18px; margin-right: 6px;
            border: 1px solid rgba(255,169,192,0.28);
        }}
        QTabBar::tab:selected {{
            background: qlineargradient(x1:0,y1:0,x2:1,y2:1,
                stop:0 {_ACCENT_DEEP}, stop:1 {_ACCENT});
            color: white;
            border-color: rgba(255,110,157,0.8);
        }}
        QTabBar::tab:hover:!selected {{ background: #ffeef6; color: {_TEXT_PRIMARY}; }}
        """
    )


# ---------------------------------------------------------------------------
# ChatLog — bubble-based conversation log
# ---------------------------------------------------------------------------


class ChatLog(QScrollArea):
    """Scrollable chat log that renders messages as styled bubbles.

    Public API (backward-compatible with ActionLog):
        append_line(text: str) -> None
        append_action(name: str, tool_input: dict) -> None
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        agent_label: str = "Agent",
        companion_label: str = "You",
    ) -> None:
        super().__init__(parent)
        self._agent_label = (agent_label or "Agent").strip() or "Agent"
        self._companion_label = (companion_label or "You").strip() or "You"
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet(f"QScrollArea {{ background: {_BG_BASE}; border: none; }}")

        self._container = QWidget()
        self._container.setStyleSheet(f"background: {_BG_BASE}; border: none;")
        self._vbox = QVBoxLayout(self._container)
        self._vbox.setContentsMargins(10, 10, 10, 10)
        self._vbox.setSpacing(4)
        # Top stretch pushes messages to the bottom of the viewport (chat-app style).
        # As messages accumulate and overflow the viewport the stretch shrinks to zero
        # and the scrollbar takes over.
        self._vbox.addStretch(1)

        self.setWidget(self._container)

        # Auto-scroll: follow new content unless the user has scrolled up.
        self._auto_scroll = True
        self.verticalScrollBar().valueChanged.connect(self._on_scroll_value_changed)
        self.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

        # File log (mirrors tui.py behaviour)
        _log_dir = Path.home() / ".cache" / "familiar-ai"
        _log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path: Path = _log_dir / "chat.log"
        with self._log_path.open("a", encoding="utf-8") as _f:
            _f.write(f"\n{'─' * 60}\n[{datetime.now():%Y-%m-%d %H:%M:%S}] セッション開始\n")

    def _on_scroll_value_changed(self, value: int) -> None:
        sb = self.verticalScrollBar()
        self._auto_scroll = value >= sb.maximum() - 20

    def _on_scroll_range_changed(self, _min: int, maximum: int) -> None:
        if self._auto_scroll:
            self.verticalScrollBar().setValue(maximum)

    def _scroll_to_bottom(self) -> None:
        self._auto_scroll = True
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    @staticmethod
    def _extract_prefixed_text(text: str, label: str) -> str | None:
        marker = f"[{label}]"
        if text.startswith(marker):
            return text[len(marker) :].strip()
        return None

    def append_line(self, text: str) -> None:
        """Add a styled bubble. Prefix determines bubble style."""
        text = text.strip()
        if not text:
            return
        log_path = getattr(self, "_log_path", None)
        if log_path is not None:
            try:
                with log_path.open("a", encoding="utf-8") as _f:
                    # Timestamp file only; bubble dispatch below uses original text.
                    _f.write(format_chat_log_line(text) + "\n")
            except OSError as exc:
                logger.warning("chat.log write failed: %s", exc)

        # Agent bubble (check first — most specific)
        agent_text = self._extract_prefixed_text(text, self._agent_label)
        if agent_text is None and self._agent_label != "Agent":
            agent_text = self._extract_prefixed_text(text, "Agent")
        if agent_text is not None:
            self._add_bubble(
                agent_text,
                prefix=self._agent_label,
                prefix_color=_ACCENT,
                bg=_BUBBLE_AGENT_BG,
                ml=4,
                mr=60,
                accent_left=True,
            )
            return

        # System error bubble
        if text.startswith("[error]"):
            self._add_bubble(
                f"⚠ {text[7:].strip()}",
                bg="#ffe9ee",
                text_color="#d83d58",
                ml=20,
                mr=20,
                small=True,
            )
            return

        # Speaker bubble: any [Name] prefix is treated as a user/speaker message.
        # This supports dynamic multi-speaker display (パパ, ママ, 推定話者, etc.).
        # Legacy [You] marker maps back to companion_label for backward compatibility.
        m = _SPEAKER_PREFIX_RE.match(text)
        if m:
            speaker_name = m.group(1)
            user_text = m.group(2)
            if speaker_name == "You":
                speaker_name = self._companion_label
            self._add_bubble(
                user_text,
                prefix=speaker_name,
                prefix_color=_TEXT_SECONDARY,
                bg=_BUBBLE_USER_BG,
                ml=60,
                mr=4,
            )
            return

        self._add_bubble(
            text,
            bg=_BUBBLE_TOOL_BG,
            text_color=_TEXT_SECONDARY,
            ml=20,
            mr=20,
            small=True,
            monospace=True,
        )

    def append_action(self, name: str, tool_input: dict) -> None:
        """Format a tool call and append it as a bubble."""
        self.append_line(format_action(name, tool_input))

    def _add_bubble(
        self,
        text: str,
        bg: str,
        ml: int = 0,
        mr: int = 0,
        prefix: str = "",
        prefix_color: str = _TEXT_SECONDARY,
        text_color: str = _TEXT_PRIMARY,
        small: bool = False,
        monospace: bool = False,
        accent_left: bool = False,
    ) -> None:
        escaped = _html.escape(text).replace("\n", "<br>")
        fs = f"{_px(11) if small else _px(13)}px"
        ff = _MONO_FONT_STACK if monospace else _UI_FONT_STACK

        if prefix:
            inner_html = (
                f'<span style="color:{prefix_color};font-size:{_px(10)}px;font-weight:600;'
                f'letter-spacing:0.04em;text-transform:uppercase;">'
                f"{_html.escape(prefix)}</span><br>"
                f'<span style="color:{text_color};font-size:{fs};font-family:{ff};">'
                f"{escaped}</span>"
            )
        else:
            inner_html = (
                f'<span style="color:{text_color};font-size:{fs};font-family:{ff};">'
                f"{escaped}</span>"
            )

        label = QLabel(inner_html)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if accent_left:
            label.setStyleSheet(
                f"background: {bg}; border-radius: 16px; padding: 10px 16px;"
                f" border: 1px solid {_BORDER};"
                f" border-left: 3px solid {_ACCENT};"
            )
        else:
            label.setStyleSheet(
                f"background: {bg}; border-radius: 16px; padding: 10px 16px;"
                f" border: 1px solid {_BORDER};"
            )
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        row = QWidget()
        row.setStyleSheet("background: transparent;")
        rl = QHBoxLayout(row)
        rl.setContentsMargins(ml, 2, mr, 2)
        rl.setSpacing(0)
        rl.addWidget(label)

        self._vbox.addWidget(row)
        self._scroll_to_bottom()
        self._log_added(row, text)

    def _log_added(self, row: QWidget, text: str) -> None:
        """吹き出しを**足した**ことをログに残す（2026-09-12 実機で露見）。

        `chat.log` は「表示関数に渡した」までしか証言しない。渡したあと足したか、足した
        あと画面内に来たか（自動スクロール）は、ここが無いと画面を見ている人にしか
        分からない。足した直後は Qt がまだ描いていないので、1周まわったあとに可視かを
        改めて残す。
        """
        sb = self.verticalScrollBar()
        n = self._vbox.count() - 1  # 先頭の伸縮1つを除いた通し番号
        head = chars(text)  # パパ・ママの言葉の頭も名前も出さない（出-dm の追補・字数だけ）
        logger.info(
            "GUI 吹き出し %d件目を足した スクロール=%d/%d %s", n, sb.value(), sb.maximum(), head
        )

        def _after() -> None:
            # 1周のあいだに窓ごと消えていることがある（閉じた直後）。それも事実として残す。
            try:
                visible = row.isVisible()
                pos, top = sb.value(), sb.maximum()
            except RuntimeError:
                logger.info("GUI 吹き出し %d件目 描いたあと 窓ごと消えていた %s", n, head)
                return
            logger.info(
                "GUI 吹き出し %d件目 描いたあと 可視=%s スクロール=%d/%d %s",
                n,
                "はい" if visible else "いいえ",
                pos,
                top,
                head,
            )

        QTimer.singleShot(0, _after)


# ---------------------------------------------------------------------------
# StreamLabel — live LLM token display with blinking cursor
# ---------------------------------------------------------------------------


class StreamLabel(QWidget):
    """Displays streaming LLM text tokens in real time.

    Public API:
        append_chunk(chunk: str) -> None
        commit_and_clear() -> str
    """

    _BLINK_MS = 500

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._chunks: list[str] = []
        self._text = ""
        self._status_text = ""
        self._cursor_on = False

        self._label = QLabel("")
        self._label.setWordWrap(True)
        self._label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._label.setStyleSheet(
            f"background: {_BG_SURFACE}; color: {_TEXT_PRIMARY};"
            f" padding: 10px 16px; border-radius: 14px;"
            f" border: 1px solid {_BORDER}; border-left: 3px solid {_ACCENT};"
            f" font-family: {_UI_FONT_STACK}; font-size: {_px(13)}px;"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._label)

        self._flush_timer = QTimer(self)
        self._flush_timer.setInterval(_STREAM_FLUSH_INTERVAL_MS)
        self._flush_timer.timeout.connect(self._flush)
        self._flush_timer.start()

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(self._BLINK_MS)
        self._blink_timer.timeout.connect(self._blink)

    def append_chunk(self, chunk: str) -> None:
        self._chunks.append(chunk)
        self._status_text = ""
        if not self._blink_timer.isActive():
            self._blink_timer.start()

    def set_status(self, text: str) -> None:
        """Display non-streaming status text (e.g., thinking elapsed time)."""
        self._status_text = text
        if not self._text and not self._chunks:
            self._label.setText(self._status_text)

    def clear_status(self) -> None:
        """Clear the status text if no streaming text is currently shown."""
        self._status_text = ""
        if not self._text and not self._chunks:
            self._label.setText("")

    def has_content(self) -> bool:
        """Whether streamed assistant text is currently visible/pending."""
        return bool(self._text or self._chunks)

    def _flush(self) -> None:
        if self._chunks:
            self._text += "".join(self._chunks)
            self._chunks.clear()
            self._update_label()

    def _blink(self) -> None:
        self._cursor_on = not self._cursor_on
        self._update_label()

    def _update_label(self) -> None:
        if self._text:
            cursor = "▊" if self._cursor_on else " "
            self._label.setText(self._text + cursor)
        elif self._status_text:
            self._label.setText(self._status_text)
        else:
            self._label.setText("")

    def commit_and_clear(self) -> str:
        """Flush pending chunks, return full accumulated text, then clear."""
        self._flush()
        text = self._text
        self._text = ""
        self._chunks.clear()
        self._status_text = ""
        self._cursor_on = False
        self._blink_timer.stop()
        self._label.setText("")
        return text

    def discard(self) -> None:
        """Discard all pending and accumulated text without returning it."""
        self._chunks.clear()
        self._text = ""
        self._status_text = ""
        self._cursor_on = False
        self._blink_timer.stop()
        self._label.setText("")


# ---------------------------------------------------------------------------
# CameraView
# ---------------------------------------------------------------------------


class CameraView(QLabel):
    """Displays the latest camera image (base64-encoded JPEG/PNG)."""

    _PLACEHOLDER_SIZE = QSize(320, 240)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(self._PLACEHOLDER_SIZE)
        self.setStyleSheet(
            f"background: {_BG_CARD}; border-radius: 18px;"
            f" border: 1px solid {_BORDER}; color: {_TEXT_SECONDARY};"
        )
        self.setText("No camera image yet")
        self.setWordWrap(True)

    def update_image(self, b64_data: str) -> None:
        """Decode a base64 image and display it."""
        try:
            raw = base64.b64decode(b64_data)
            qimage = QImage.fromData(raw)
            if qimage.isNull():
                logger.warning("CameraView: could not decode image data")
                return
            pixmap = QPixmap.fromImage(qimage)
            scaled = pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(scaled)
        except Exception:
            logger.exception("CameraView.update_image failed")


# ---------------------------------------------------------------------------
# 状態表示（気分 PAD・drive5・在席・顔ぶれ・話者）の整形とパネル
# ---------------------------------------------------------------------------

_SOURCE_LABELS = {
    "face": "顔",
    "voice": "声",
    "manual": "手動",
    "auto": "自動",
    "text": "文",
    "llm": "推定",
}


def format_speaker_line(status: "dict | None", fallback: str) -> str:
    """speaker_status → 「話者: 名前（由来 確信度）」。status が無ければ fallback。"""
    if not status or not status.get("name"):
        return f"話者: {fallback}"
    name = status["name"]
    src = _SOURCE_LABELS.get(status.get("source", ""), status.get("source") or "?")
    conf = status.get("confidence")
    if conf is None:
        return f"話者: {name}（{src}）"
    return f"話者: {name}（{src} {conf:.2f}）"


def format_timer_rows(
    frame: str, *, ringing: bool, alarm_frame: str, stopwatch_frame: str = ""
) -> "list[str]":
    """`[タイマー]`／`[アラーム]` の枠（主LLM に渡す文）を、パネルの行にする（環-p・2026-09-18）。

    見出し行（`[タイマー]`）と行頭の「- 」を落とすだけ。鳴っていれば先頭に 🔔。何も無ければ 1 行。
    実機で「鳴っているのか・止まっているのか」が GUI から読めなかった。
    """
    out: list[str] = ["🔔 鳴っている"] if ringing else []
    for text in (frame, alarm_frame, stopwatch_frame):
        for line in (text or "").splitlines():
            line = line.strip()
            if not line or line.startswith("["):
                continue
            out.append(line[2:] if line.startswith("- ") else line)
    return out or ["（タイマー・アラーム・ストップウォッチなし）"]


def format_sensor_rows(reading: "tuple[str, int, float] | None", basis: str) -> "list[str]":
    """センサの最新の読みと、話者の根拠（環-p-ろ・2026-09-19）。

    パネルは PMM の顔ぶれ表しか映さず、センサが人を見ていても「（顔ぶれなし）」に見えた（実機 11:34）。
    居るか（センサ）と誰か（顔ぶれ表）は別の層なので、両方を出す。
    """
    if reading is None:
        first = "センサ：（まだ見ていない）"
    else:
        pose, people, age = reading
        who = f" {people} 人" if people > 0 else "誰も居ない"
        first = f"センサ：{pose} に{who}（{int(age)} 秒前）"
    return [first, f"話者の根拠：{basis or '—'}"]


def format_presence_rows(rows: "list[dict]") -> "list[str]":
    """presence_status → 表示行。話者は ★、顔ぶれゼロは注記。"""
    if not rows:
        return ["（顔ぶれなし）"]
    out: list[str] = []
    for r in rows:
        mark = "★ " if r.get("is_speaker") else "・"
        name = r.get("name", "?")
        conf = r.get("confidence")
        out.append(f"{mark}{name}" if conf is None else f"{mark}{name} {conf:.2f}")
    return out


class LabeledBar(QWidget):
    """1本の [0,1] バー（表示名を直接受ける汎用版）。"""

    def __init__(self, display_name: str, color: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(0, 2, 0, 2)
        vbox.setSpacing(2)

        header = QHBoxLayout()
        name_lbl = QLabel(display_name)
        name_lbl.setStyleSheet(
            f"color: {color}; font-size: {_px(10)}px; font-weight: 600; background: transparent;"
            f" letter-spacing: 0.03em;"
        )
        header.addWidget(name_lbl)
        header.addStretch()
        self._pct_label = QLabel("0%")
        self._pct_label.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; background: transparent;"
        )
        header.addWidget(self._pct_label)
        vbox.addLayout(header)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(6)
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: rgba(127,115,148,0.16); border-radius: 3px; border: none; }}"
            f"QProgressBar::chunk {{"
            f" background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            f" stop:0 rgba(0,0,0,0), stop:0.3 {color}55, stop:1 {color});"
            f" border-radius: 3px;"
            f"}}"
        )
        vbox.addWidget(self._bar)

        self._anim = QPropertyAnimation(self._bar, b"value")
        self._anim.setDuration(500)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def set_level(self, level: float) -> None:
        target = int(max(0.0, min(1.0, level)) * 100)
        self._anim.stop()
        self._anim.setStartValue(self._bar.value())
        self._anim.setEndValue(target)
        self._anim.start()
        self._pct_label.setText(f"{target}%")


class MoodPanel(QWidget):
    """気分（PAD 4軸）＋派生感情ラベル。2秒ごとに mood レジスタを読む。"""

    _AXES = [
        ("p", "快 P", _ACCENT),
        ("pn", "不快 Pn", "#ff6b73"),
        ("a", "高ぶり A", "#ffb35f"),
        ("dom", "支配 Dom", "#7adcff"),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        title = QLabel("気分（PAD）")
        title.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; font-weight: 600;"
            f" background: transparent; letter-spacing: 0.1em;"
        )
        layout.addWidget(title)

        self._label = QLabel("—")
        self._label.setStyleSheet(
            f"color: {_ACCENT_DEEP}; font-size: {_px(14)}px; font-weight: 700; background: transparent;"
        )
        layout.addWidget(self._label)

        self._bars: dict[str, LabeledBar] = {}
        for key, disp, color in self._AXES:
            bar = LabeledBar(disp, color)
            self._bars[key] = bar
            layout.addWidget(bar)
        layout.addStretch()

        timer = QTimer(self)
        timer.timeout.connect(self._refresh)
        timer.start(2000)
        self._refresh()

    def _refresh(self) -> None:
        try:
            from .emotion_pad import label_from_pad
            from .mood_register import load_current_mood

            from .db import read_if_free

            read, mood = read_if_free(load_current_mood)  # 錠を待たない（環-be）
            if not read or mood is None:
                return
            self._label.setText(label_from_pad(mood))
            for key, bar in self._bars.items():
                bar.set_level(getattr(mood, key))
        except Exception:
            pass


class DrivePanel(QWidget):
    """欲動 drive5。2秒ごとに drive レジスタを読む。"""

    _AXES = [
        ("seeking", "探索", "#5ea1ff"),
        ("rest", "休息", "#8a94a6"),
        ("bond", "絆", "#ff7ea3"),
        ("safety", "安全", "#7adcff"),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        title = QLabel("欲動（drive5）")
        title.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; font-weight: 600;"
            f" background: transparent; letter-spacing: 0.1em;"
        )
        layout.addWidget(title)

        self._bars: dict[str, LabeledBar] = {}
        for key, disp, color in self._AXES:
            bar = LabeledBar(disp, color)
            self._bars[key] = bar
            layout.addWidget(bar)
        layout.addStretch()

        timer = QTimer(self)
        timer.timeout.connect(self._refresh)
        timer.start(2000)
        self._refresh()

    def _refresh(self) -> None:
        try:
            from .drive_register import load_current_drives

            from .db import read_if_free

            read, d = read_if_free(load_current_drives)  # 錠を待たない（環-be）
            if not read or d is None:
                return
            for key, bar in self._bars.items():
                bar.set_level(getattr(d, key))
        except Exception:
            pass


class PresencePanel(QWidget):
    """在席・顔ぶれ・話者（統合判断）。get_pmm() で PMM を取り、2秒ごとに更新する。"""

    def __init__(
        self, get_pmm, fallback_speaker: str, parent: QWidget | None = None, get_agent=None
    ) -> None:
        super().__init__(parent)
        self._get_pmm = get_pmm
        self._get_agent = get_agent or (lambda: None)  # タイマーの状況（環-p）を読む口
        self._fallback = fallback_speaker

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        title = QLabel("在席・顔ぶれ・話者")
        title.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; font-weight: 600;"
            f" background: transparent; letter-spacing: 0.1em;"
        )
        layout.addWidget(title)

        self._speaker_lbl = QLabel(f"話者: {fallback_speaker}")
        self._speaker_lbl.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-size: {_px(12)}px; font-weight: 600; background: transparent;"
        )
        layout.addWidget(self._speaker_lbl)

        self._present_lbl = QLabel("（起動待ち）")
        self._present_lbl.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(11)}px; background: transparent;"
        )
        self._present_lbl.setWordWrap(True)
        layout.addWidget(self._present_lbl)

        # センサの読みと話者の根拠（環-p-ろ・2026-09-19）。
        self._sensor_lbl = QLabel("センサ：（まだ見ていない）\n話者の根拠：—")
        self._sensor_lbl.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; background: transparent;"
        )
        self._sensor_lbl.setWordWrap(True)
        layout.addWidget(self._sensor_lbl)

        # タイマーの状況（環-p・2026-09-18）。`[タイマー]`／`[アラーム]` の枠と鳴っているかを 2 秒ごとに。
        timer_title = QLabel("タイマー")
        timer_title.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; font-weight: 600;"
            f" background: transparent; letter-spacing: 0.1em;"
        )
        layout.addWidget(timer_title)
        self._timer_lbl = QLabel("（タイマー・アラーム・ストップウォッチなし）")
        self._timer_lbl.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(11)}px; background: transparent;"
        )
        self._timer_lbl.setWordWrap(True)
        layout.addWidget(self._timer_lbl)
        layout.addStretch()

        timer = QTimer(self)
        timer.timeout.connect(self._refresh)
        timer.start(2000)
        self._refresh()

    def _refresh(self) -> None:
        try:
            pmm = self._get_pmm()
        except Exception:
            pmm = None
        if pmm is None:
            self._speaker_lbl.setText(f"話者: {self._fallback}")
            self._present_lbl.setText("（起動待ち）")
            return
        try:
            self._speaker_lbl.setText(format_speaker_line(pmm.speaker_status(), self._fallback))
            self._present_lbl.setText("\n".join(format_presence_rows(pmm.presence_status())))
        except Exception:
            pass
        try:
            # タイマーの表示は DB から読む。錠が空いていなければ待たずに前の表示のままにする（環-be・`read_if_free`）。
            from .db import read_if_free

            read, rows = read_if_free(self._timer_rows)
            if read and rows is not None:
                self._timer_lbl.setText("\n".join(rows))
        except Exception:
            pass
        try:
            self._sensor_lbl.setText("\n".join(self._sensor_rows()))
        except Exception:
            pass

    def _sensor_rows(self) -> "list[str]":
        agent = self._get_agent()
        if agent is None:
            return format_sensor_rows(None, "")
        reading = None
        sensor = getattr(agent, "_occupancy_sensor", None)
        with contextlib.suppress(Exception):
            reading = sensor.last_reading() if sensor is not None else None
        basis = ""
        with contextlib.suppress(Exception):
            basis = str(agent.speaker_basis())
        return format_sensor_rows(reading, basis)

    def _timer_rows(self) -> "list[str]":
        """器（`_timer_tool`・`_alarm_tool`・`_stopwatch_tool`・`timer_ringing`）から読むだけ。無ければ「なし」。"""
        agent = self._get_agent()
        if agent is None:
            return ["（タイマー・アラーム・ストップウォッチなし）"]

        def frame_of(name: str) -> str:
            tool = getattr(agent, name, None)
            try:
                return str(tool.frame() or "") if tool is not None else ""
            except Exception:  # noqa: BLE001
                return ""

        try:
            ringing = bool(agent.timer_ringing())  # DIF はループが持つ（agent には _dif が無い）
        except Exception:  # noqa: BLE001
            ringing = False
        return format_timer_rows(
            frame_of("_timer_tool"),
            ringing=ringing,
            alarm_frame=frame_of("_alarm_tool"),
            stopwatch_frame=frame_of("_stopwatch_tool"),
        )


# ---------------------------------------------------------------------------
# SettingsDialog
# ---------------------------------------------------------------------------


class SettingsDialog(QDialog):
    """Settings dialog with 4 tabs: Agent, Voice, Camera, Advanced."""

    def __init__(
        self,
        config: "AgentConfig",
        env_path: Path,
        *,
        setup_mode: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._env_path = env_path
        self._setup_mode = setup_mode
        self._setup = setup_config_from_agent_config(config)
        self._field_widgets: dict[str, QWidget] = {}
        self.setWindowTitle("Set up familiar-ai" if setup_mode else _t("settings_window_title"))
        self.setMinimumWidth(760)
        self.setModal(True)

        vbox = QVBoxLayout(self)
        vbox.setContentsMargins(16, 16, 16, 12)
        vbox.setSpacing(12)

        if setup_mode:
            intro = QLabel(
                "Enter the minimum settings to get familiar-ai running. "
                "You can fill the rest in later from Settings."
            )
            intro.setWordWrap(True)
            intro.setStyleSheet(
                f"color: {_TEXT_SECONDARY}; font-size: {_px(12)}px; background: transparent;"
            )
            vbox.addWidget(intro)

        tabs = QTabWidget()
        vbox.addWidget(tabs)

        for section in sections_for_mode(setup_mode=setup_mode):
            tab = QWidget()
            tab.setStyleSheet("background: transparent;")
            form = QFormLayout(tab)
            self._style_form(form)
            if section == "agent":
                # 名前の正本は `ME.md` なので、ここでは書けない。ただし**どう呼べば
                # 沈黙依頼が通るか**は見えている必要があるので、読むだけの行を置く。
                names = list(getattr(config, "agent_names", None) or [])
                shown = "、".join(names) if names else getattr(config, "agent_name", "")
                label = QLabel(shown or "（ME.md に「名前： …」を書く）")
                label.setWordWrap(True)
                form.addRow(self._form_label("settings_field_agent_names"), label)
            for field in iter_setting_fields(section=section, setup_mode=setup_mode):
                widget = self._create_field_widget(field)
                self._field_widgets[field.attr] = widget
                form.addRow(self._form_label(field.label), widget)
            tabs.addTab(tab, _t(SECTION_LABELS[section]))

        # Buttons
        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self._save)
        btn_box.rejected.connect(self.reject)
        vbox.addWidget(btn_box)

    def _save(self) -> None:
        config = self._build_setup_config()
        errors = validate_setup_config(config, setup_mode=self._setup_mode)
        if errors:
            QMessageBox.warning(self, "Setup incomplete", "\n".join(errors))
            return
        try:
            save_setup_config(
                config,
                path=self._env_path,
                preserve_empty_sensitive=True,
            )
        except Exception as exc:
            QMessageBox.warning(self, _t("settings_save_failed_title"), str(exc))
            return
        if not self._setup_mode:
            # 保存した瞬間に効かせる（`.env` → `os.environ`）。呼ぶたびに `.env` を読むもの
            # （タイマーの振る舞い 3 つ・`TimerTool.flags()`）はこれで再起動なしに変わる。
            # 集音の作り直しは `/reload` が担う（ここでは触らない）。
            try:
                from .env_reload import reload_env

                reload_env(self._env_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("設定を保存したが .env を読み直せなかった: %s", exc)

        QMessageBox.information(
            self,
            _t("settings_saved_title"),
            (
                "Configuration saved. familiar-ai will use it on the next launch."
                if self._setup_mode
                else _t("settings_saved_message")
            ),
        )
        self.accept()

    @staticmethod
    def _style_form(form: QFormLayout) -> None:
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(11)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

    def _form_label(self, key_or_text: str) -> QLabel:
        try:
            text = _t(key_or_text)
        except KeyError:
            text = key_or_text
        label = QLabel(text)
        label.setMinimumWidth(180)
        label.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-size: {_px(13)}px; font-weight: 600;"
            f"padding-right: 6px; background: transparent;"
        )
        return label

    def _create_field_widget(self, field: SettingField) -> QWidget:
        value = getattr(self._setup, field.attr)
        if field.widget == "combo":
            combo = QComboBox()
            combo.addItems(list(field.options))
            _set_combo(combo, str(value))
            return combo
        if field.widget == "bool":
            combo = QComboBox()
            combo.addItems(["false", "true"])
            _set_combo(combo, "true" if bool(value) else "false")
            return combo
        line = QLineEdit(str(value))
        if field.widget == "password":
            line.setEchoMode(QLineEdit.EchoMode.Password)
        if field.placeholder_key:
            line.setPlaceholderText(_t(field.placeholder_key))
        return line

    def _read_field_value(self, field: SettingField) -> str | bool:
        widget = self._field_widgets[field.attr]
        if isinstance(widget, QComboBox):
            current = widget.currentText()
            if field.widget == "bool":
                return current == "true"
            return current
        if isinstance(widget, QLineEdit):
            return widget.text()
        raise TypeError(f"Unsupported widget for {field.attr}")

    def _build_setup_config(self) -> SetupConfig:
        values: dict[str, str | bool] = {}
        for field in iter_setting_fields(setup_mode=self._setup_mode):
            values[field.attr] = self._read_field_value(field)
        for field in iter_setting_fields(setup_mode=False):
            values.setdefault(field.attr, cast(str | bool, getattr(self._setup, field.attr)))
        return SetupConfig(**cast(dict[str, Any], values))


def _set_combo(combo: QComboBox, value: str) -> None:
    """Select a combo box item by value, ignoring if not found."""
    idx = combo.findText(value)
    if idx >= 0:
        combo.setCurrentIndex(idx)


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------


class FamiliarWindow(QMainWindow):
    """Main application window."""

    def __init__(self, config: "AgentConfig") -> None:
        super().__init__()
        self._config = config
        self._agent: EmbodiedAgent | None = None
        self._request_open = False  # ループの求めが開いているか（停止ボタンが従う・環-j）
        self._agent_display_name = (config.agent_name or "Agent").strip() or "Agent"
        self._companion_display_name = _t("gui_estimated_speaker")
        self._input_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._agent_running = False
        self._agent_ready = False
        self._agent_init_failed = False
        self._startup_status = "Starting familiar-ai..."
        self._last_error = ""
        self._closing = False
        self._shutdown_requested = False
        self._shutdown_done = False
        self._shutdown_task: asyncio.Task[None] | None = None
        self._cancel_requested = False
        self._agent_task: asyncio.Task[str] | None = None
        self._queue_task: asyncio.Task[None] | None = None
        self._init_task: asyncio.Task[None] | None = None
        self._startup_status_task: asyncio.Task[None] | None = None
        self._look_preview_task: asyncio.Task[None] | None = None
        self._look_preview_until: float = 0.0
        self._look_preview_disabled = False
        self._last_social_fire: float = 0.0
        self._realtime_stt: RealtimeSttController | None = create_realtime_stt_controller()
        self._realtime_stt_task: asyncio.Task[None] | None = None
        # 機器の見張り（知-bv）。起動の終わりに立て、閉じるときに取り消す。
        self._device_watch_task: asyncio.Task[None] | None = None
        # 見張るマイクの聞き取り。始めるのに失敗すると `_realtime_stt` は None になるが、見張りはこちらで始め直す。
        self._watched_stt: RealtimeSttController | None = None
        self._last_lag_tick = time.perf_counter()
        self._lag_timer = QTimer(self)
        self._lag_timer.setInterval(int(_GUI_LOOP_LAG_CHECK_SEC * 1000))
        self._lag_timer.timeout.connect(self._report_event_loop_lag)
        self._lag_timer.start()
        # 主のスレッドが 5 秒止まったら、いる場所を 1 回残す（環-be）。時計が鳴るたびに打つ。`stall_dump_after_sec` 秒
        # 打たれなければ、止まりの最中の全スレッドの場所を、過去のログと同じ所へ起動ごとのファイルで書き出す（見張りの
        # スレッドも止まる止まり用。空なら閉じるときに消す・14 日で消すのは `main.setup_logging`）。
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._stall_watch = StallWatch(
            thread_id=threading.main_thread().ident,
            dump_path=Path.home() / ".cache" / "familiar-ai" / "logs" / f"stall_dumps.{stamp}.log",
            dump_after_sec=float(getattr(config, "stall_dump_after_sec", 8.0)),
        )
        self._stall_watch.start()
        self._stall_watch.arm()
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(350)
        self._status_timer.timeout.connect(self._refresh_status_card)
        self._status_timer.start()

        self.setWindowTitle(f"familiar-ai  {__version__}")
        self.resize(1260, 820)
        self.setStyleSheet(f"background: {_BG_BASE};")
        self._build_ui()
        self._set_input_enabled(False)
        self._stream.set_status(self._startup_status)
        self._refresh_status_card()

        self._queue_task = self._create_task(self._process_queue())
        self._init_task = self._create_task(self._initialize_agent())

    def _create_task(self, coro) -> asyncio.Task[Any]:
        """Create an asyncio task from GUI sync callbacks safely.

        `asyncio.create_task()` requires a running loop and fails during
        early window construction on some platforms (notably Windows).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        return loop.create_task(coro)

    def _camera_rtsp_url(self) -> str | None:
        config = getattr(self, "_config", None) or getattr(
            getattr(self, "_agent", None), "config", None
        )
        if config is None:
            return None
        cam = config.camera
        if not cam.is_rtsp():
            return None
        return str(cam.stream_url("stream1"))

    @staticmethod
    def _look_preview_seconds_for_degrees(degrees: int | None) -> float:
        """Map look degrees to preview duration (short look -> shorter preview)."""
        raw = 30 if degrees is None else degrees
        clamped = max(1, min(90, int(raw)))
        sec = clamped / 45.0
        return max(_GUI_LOOK_PREVIEW_MIN_SEC, min(_GUI_LOOK_PREVIEW_MAX_SEC, sec))

    def _refresh_occupancy_camera(self) -> None:
        """在席確認カメラ：OccupancySensor の直近フレームを表示する。

        look-preview（カメラ移動時のライブ表示）中はそちらを優先し上書きしない。
        カメラ未設定・フレーム未取得なら何もしない（従来のプレースホルダのまま）。
        """
        if time.perf_counter() < getattr(self, "_look_preview_until", 0.0):
            return
        agent = getattr(self, "_agent", None)
        # 在席の確認は `OccupancySensor` が行う（顔ベースの常駐から置き換え）。直近に見た
        # フレームをそのまま在席確認のカメラ映像として出す。
        watcher = getattr(agent, "_occupancy_sensor", None) if agent is not None else None
        if watcher is None:
            return
        try:
            b64 = watcher.latest_frame_b64()
        except Exception:
            b64 = None
        if b64:
            self._camera.update_image(b64)

    def _request_look_preview(self, degrees: int | None = None) -> None:
        """Start/extend a short live preview window for look() actions."""
        if self._look_preview_disabled:
            return
        stream_url = self._camera_rtsp_url()
        if not stream_url:
            return
        duration = self._look_preview_seconds_for_degrees(degrees) + _GUI_LOOK_PREVIEW_GRACE_SEC
        self._look_preview_until = max(self._look_preview_until, time.perf_counter() + duration)
        if self._look_preview_task and not self._look_preview_task.done():
            return
        self._look_preview_task = self._create_task(self._run_look_preview(stream_url))

    async def _run_look_preview(self, stream_url: str) -> None:
        """Render low-FPS RTSP frames while look() is in progress.

        Uses cv2.VideoCapture (bundled in the opencv-python wheel) instead of
        shelling out to ffmpeg — no system ffmpeg required.
        """
        try:
            import cv2
        except ImportError:
            logger.warning("Live look preview disabled: opencv-python not installed")
            self._look_preview_disabled = True
            return

        loop = asyncio.get_event_loop()
        frame_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2)
        min_interval = 1.0 / max(1, _GUI_LOOK_PREVIEW_FPS)

        def _capture() -> None:
            cap = cv2.VideoCapture(stream_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                loop.call_soon_threadsafe(frame_queue.put_nowait, None)
                return
            try:
                while not self._closing and time.perf_counter() < self._look_preview_until:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    new_w = 640
                    new_h = int(h * new_w / w) if w > 0 else h
                    frame = cv2.resize(frame, (new_w, new_h))
                    _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    try:
                        loop.call_soon_threadsafe(frame_queue.put_nowait, jpg.tobytes())
                    except Exception:
                        pass
                    time.sleep(min_interval)
            finally:
                cap.release()
                loop.call_soon_threadsafe(frame_queue.put_nowait, None)

        capture_future = loop.run_in_executor(None, _capture)
        last_emit = 0.0

        try:
            while not self._closing and time.perf_counter() < self._look_preview_until:
                try:
                    jpg_bytes = await asyncio.wait_for(
                        frame_queue.get(), timeout=_GUI_LOOK_PREVIEW_READ_TIMEOUT_SEC
                    )
                except asyncio.TimeoutError:
                    continue
                if jpg_bytes is None:
                    break
                now = time.perf_counter()
                if now - last_emit < min_interval:
                    continue
                self._camera.update_image(base64.b64encode(jpg_bytes).decode("ascii"))
                last_emit = now
        finally:
            with contextlib.suppress(Exception):
                await capture_future
            self._look_preview_task = None

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        central.setStyleSheet(f"background: {_BG_BASE};")
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ── Left panel ──────────────────────────────────────────
        left = QWidget()
        left.setStyleSheet(f"background: {_BG_BASE};")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        # Header bar
        header = QWidget()
        header.setStyleSheet(
            f"background: {_BG_SURFACE}; border-radius: 16px; border: 1px solid {_BORDER};"
        )
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 10, 10, 10)
        header_layout.setSpacing(8)

        title_lbl = QLabel("✦ familiar-ai")
        title_lbl.setStyleSheet(
            f"color: {_ACCENT_DEEP}; font-size: {_px(15)}px; font-weight: 700; background: transparent;"
            f" letter-spacing: -0.02em;"
        )
        header_layout.addWidget(title_lbl)
        header_layout.addStretch()

        settings_btn = QPushButton(_t("settings_button"))
        settings_btn.setToolTip(_t("settings_button_tooltip"))
        settings_btn.setFixedHeight(48)
        settings_btn.setMinimumWidth(160)
        settings_btn.setStyleSheet(
            f"QPushButton {{ background: #fff2f8; border-radius: 16px;"
            f" border: 1px solid {_BORDER};"
            f" padding: 0 16px; font-size: {_px(12)}px; color: {_TEXT_SECONDARY}; }}"
            f"QPushButton:hover {{ background: #ffe7f2; color: {_TEXT_PRIMARY}; }}"
        )
        settings_btn.clicked.connect(self._open_settings)
        header_layout.addWidget(settings_btn)

        self._restart_stt_btn = QPushButton("↻ STT")
        self._restart_stt_btn.setToolTip("Restart realtime STT")
        self._restart_stt_btn.setFixedHeight(48)
        self._restart_stt_btn.setMinimumWidth(130)
        self._restart_stt_btn.setStyleSheet(
            f"QPushButton {{ background: #f7fbff; border-radius: 16px;"
            f" border: 1px solid {_BORDER};"
            f" padding: 0 16px; font-size: {_px(12)}px; color: {_TEXT_SECONDARY}; }}"
            f"QPushButton:hover {{ background: #eef6ff; color: {_TEXT_PRIMARY}; }}"
            f"QPushButton:disabled {{ background: rgba(127,115,148,0.12); color: {_TEXT_SECONDARY}; }}"
        )
        self._restart_stt_btn.setEnabled(self._realtime_stt is not None)
        self._restart_stt_btn.clicked.connect(self._on_restart_stt_clicked)
        header_layout.addWidget(self._restart_stt_btn)

        self._ime_btn = QPushButton("あ")
        self._ime_btn.setToolTip("日本語入力のON/OFFを切り替えます (fcitx5-remote -t)")
        self._ime_btn.setFixedHeight(48)
        self._ime_btn.setFixedWidth(56)
        self._ime_btn.setStyleSheet(
            f"QPushButton {{ background: #f0f8ff; border-radius: 16px;"
            f" border: 1px solid {_BORDER};"
            f" padding: 0 8px; font-size: {_px(15)}px; color: {_TEXT_PRIMARY}; font-weight: 700; }}"
            f"QPushButton:hover {{ background: #e0f0ff; color: {_ACCENT_DEEP}; }}"
            f"QPushButton:pressed {{ background: #d0e8ff; }}"
        )
        self._ime_btn.clicked.connect(self._on_ime_toggle_clicked)
        # check if fcitx5-remote is available
        import shutil as _shutil

        self._ime_btn.setVisible(bool(_shutil.which("fcitx5-remote")))
        header_layout.addWidget(self._ime_btn)

        # refresh IME button label every 800 ms
        self._ime_timer = QTimer(self)
        self._ime_timer.setInterval(800)
        self._ime_timer.timeout.connect(self._refresh_ime_btn)
        if self._ime_btn.isVisible():
            self._ime_timer.start()

        left_layout.addWidget(header)

        status_card = QWidget()
        status_card.setStyleSheet(
            f"background: {_BG_SURFACE}; border-radius: 16px; border: 1px solid {_BORDER};"
        )
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(16, 12, 16, 12)
        status_layout.setSpacing(8)

        self._status_headline = QLabel("Starting up")
        self._status_headline.setStyleSheet(
            f"color: {_TEXT_PRIMARY}; font-size: {_px(13)}px; font-weight: 700; background: transparent;"
        )
        status_layout.addWidget(self._status_headline)

        self._status_detail = QLabel(self._startup_status)
        self._status_detail.setWordWrap(True)
        self._status_detail.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(11)}px; background: transparent;"
        )
        status_layout.addWidget(self._status_detail)

        self._status_readiness = QLabel("")
        self._status_readiness.setWordWrap(True)
        self._status_readiness.setStyleSheet(
            f"color: {_TEXT_SECONDARY}; font-size: {_px(10)}px; background: transparent;"
            f"font-family: {_MONO_FONT_STACK};"
        )
        status_layout.addWidget(self._status_readiness)

        self._status_error_label = QLabel("")
        self._status_error_label.setWordWrap(True)
        self._status_error_label.setStyleSheet(
            "color: #c13f4d; font-size: 12px; background: transparent;"
        )
        status_layout.addWidget(self._status_error_label)

        status_actions = QHBoxLayout()
        status_actions.setSpacing(8)
        self._copy_diag_btn = QPushButton("Copy diagnostics")
        self._copy_diag_btn.clicked.connect(self._copy_diagnostics)
        status_actions.addWidget(self._copy_diag_btn)

        self._test_api_btn = QPushButton("Test API")
        self._test_api_btn.clicked.connect(lambda: self._create_task(self._run_backend_test()))
        status_actions.addWidget(self._test_api_btn)

        self._test_camera_btn = QPushButton("Test camera")
        self._test_camera_btn.clicked.connect(lambda: self._create_task(self._run_camera_test()))
        status_actions.addWidget(self._test_camera_btn)

        self._test_stt_btn = QPushButton("Test STT")
        self._test_stt_btn.clicked.connect(lambda: self._create_task(self._run_stt_test()))
        status_actions.addWidget(self._test_stt_btn)
        # パジュの状態図の窓（環-bb 三段目）。開いているあいだ、状態の輪（350 ミリ秒）がいまの状態を光らせる。
        self._state_chart_btn = QPushButton("状態図")
        self._state_chart_btn.clicked.connect(self._open_state_chart)
        status_actions.addWidget(self._state_chart_btn)
        status_actions.addStretch()
        status_layout.addLayout(status_actions)
        left_layout.addWidget(status_card)

        # Chat log
        self._log = ChatLog(
            agent_label=self._agent_display_name,
            companion_label=self._companion_display_name,
        )
        left_layout.addWidget(self._log, stretch=5)

        # Stream label
        self._stream = StreamLabel()
        self._stream.setMinimumHeight(110)
        left_layout.addWidget(self._stream, stretch=1)

        # Input row — pill QLineEdit + circular send button
        input_row = QHBoxLayout()
        input_row.setSpacing(8)

        self._input = QLineEdit()
        self._input.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, True)
        self._input.setPlaceholderText(_t("gui_input_placeholder"))
        self._input.setObjectName("msgInput")
        self._input.setStyleSheet(
            f"QLineEdit#msgInput {{"
            f" border-radius: 999px; padding: 10px 20px;"
            f" background: {_BG_SURFACE}; border: 1px solid {_BORDER};"
            f" color: {_TEXT_PRIMARY}; font-size: {_px(13)}px;"
            f" font-family: {_UI_FONT_STACK};"
            f"}}"
            f"QLineEdit#msgInput:focus {{"
            f" border-color: {_ACCENT}; background: #fff8fc;"
            f"}}"
        )
        self._input.returnPressed.connect(self._on_send)
        input_row.addWidget(self._input)

        self._send_btn = QPushButton("⬆")
        self._send_btn.setFixedSize(60, 60)
        self._send_btn.setObjectName("sendBtn")
        self._send_btn.setStyleSheet(
            f"QPushButton#sendBtn {{"
            f" background: qlineargradient(x1:0,y1:0,x2:1,y2:1,"
            f" stop:0 {_ACCENT_DEEP}, stop:1 {_ACCENT});"
            f" border-radius: 30px; border: none;"
            f" font-size: {_px(18)}px; color: white;"
            f"}}"
            f"QPushButton#sendBtn:hover {{"
            f" background: qlineargradient(x1:0,y1:0,x2:1,y2:1,"
            f" stop:0 #ff5f96, stop:1 #ff9fbc);"
            f"}}"
            f"QPushButton#sendBtn:disabled {{"
            f" background: rgba(127,115,148,0.15); color: {_TEXT_SECONDARY};"
            f"}}"
        )
        self._send_btn.clicked.connect(self._on_send)
        input_row.addWidget(self._send_btn)

        self._stop_btn = QPushButton("■")
        self._stop_btn.setFixedSize(60, 60)
        self._stop_btn.setObjectName("stopBtn")
        self._stop_btn.setToolTip(_t("gui_cancel_turn_tooltip"))
        self._stop_btn.setStyleSheet(
            f"QPushButton#stopBtn {{"
            f" background: rgba(255,107,115,0.20);"
            f" border-radius: 30px; border: 1px solid rgba(255,107,115,0.52);"
            f" font-size: {_px(14)}px; color: #e34f5d;"
            f"}}"
            f"QPushButton#stopBtn:hover {{"
            f" background: rgba(255,107,115,0.30); color: #c13f4d;"
            f"}}"
            f"QPushButton#stopBtn:disabled {{"
            f" background: rgba(127,115,148,0.12); color: {_TEXT_SECONDARY};"
            f" border-color: rgba(127,115,148,0.20);"
            f"}}"
        )
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_cancel_clicked)
        input_row.addWidget(self._stop_btn)
        left_layout.addLayout(input_row)

        # ── Right panel ─────────────────────────────────────────
        right = QWidget()
        right.setFixedWidth(360)
        right.setStyleSheet(f"background: {_BG_BASE};")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        self._camera = CameraView()
        right_layout.addWidget(self._camera, stretch=3)

        # 在席確認カメラ：OccupancySensor が撮った直近フレームを定期表示する。
        self._occupancy_cam_timer = QTimer(self)
        self._occupancy_cam_timer.setInterval(2000)
        self._occupancy_cam_timer.timeout.connect(self._refresh_occupancy_camera)
        self._occupancy_cam_timer.start()

        def _card(widget: QWidget) -> QWidget:
            card = QWidget()
            card.setStyleSheet(
                f"background: {_BG_ELEVATED}; border-radius: 18px; border: 1px solid {_BORDER};"
            )
            cv = QVBoxLayout(card)
            cv.setContentsMargins(0, 0, 0, 0)
            widget.setStyleSheet("background: transparent;")
            cv.addWidget(widget)
            return card

        # 在席・顔ぶれ・話者（カメラ直下）＝統合判断の場所（PMM）に繋ぐ。
        self._presence_panel = PresencePanel(
            lambda: getattr(getattr(self, "_agent", None), "_pmm", None),
            self._companion_display_name,
            get_agent=lambda: getattr(self, "_agent", None),
        )
        right_layout.addWidget(_card(self._presence_panel))

        # 気分（PAD）と drive5 は縦に長いので NoFocus のスクロールへ。
        # NoFocus にするのは、入力欄（self._input）の IME フォーカスコンテキストを
        # 奪わないため（下の scroll.setFocusProxy(self._input) と同じ配慮）。
        state_scroll = QScrollArea()
        state_scroll.setWidgetResizable(True)
        state_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        state_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        state_inner = QWidget()
        state_inner.setStyleSheet("background: transparent;")
        state_inner_v = QVBoxLayout(state_inner)
        state_inner_v.setContentsMargins(0, 0, 0, 0)
        state_inner_v.setSpacing(8)
        self._mood_panel = MoodPanel()
        self._drive_panel = DrivePanel()
        state_inner_v.addWidget(_card(self._mood_panel))
        state_inner_v.addWidget(_card(self._drive_panel))
        state_inner_v.addStretch()
        state_scroll.setWidget(state_inner)
        right_layout.addWidget(state_scroll, stretch=2)

        # Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setStyleSheet(
            "QSplitter::handle { background: rgba(255,169,192,0.42); width: 2px; }"
        )
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter)

        scroll = _IMEAwareScrollArea()
        scroll.setWidget(central)
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(f"QScrollArea {{ background: {_BG_BASE}; border: none; }}")
        # Redirect focus from the scroll area and its viewport to the text input field.
        # This ensures IBus sees the QLineEdit's input context when Zenkaku/Hankaku is pressed,
        # regardless of whether the user has clicked the input field explicitly.
        scroll.setFocusProxy(self._input)
        scroll.viewport().setFocusProxy(self._input)
        self.setCentralWidget(scroll)

    def _set_input_enabled(self, enabled: bool) -> None:
        self._input.setEnabled(enabled)
        self._send_btn.setEnabled(enabled)

    def _set_startup_status(self, text: str) -> None:
        self._startup_status = text
        if not self._agent_running and not self._stream.has_content():
            self._stream.set_status(text)
        self.setWindowTitle(f"familiar-ai  {__version__}  ⏳ {text}")
        self._refresh_status_card()

    def _set_last_error(self, message: str | None) -> None:
        self._last_error = (message or "").strip()
        self._refresh_status_card()

    def _open_state_chart(self) -> None:
        """状態図の窓を開く（環-bb 三段目）。開いていれば前へ出す。"""
        try:
            from .gui_state_chart import StateChartWindow

            win = getattr(self, "_state_chart", None)
            if win is None:
                win = self._state_chart = StateChartWindow()
            win.show()
            win.raise_()
            win.refresh(getattr(self._agent, "paju_state", None))
        except Exception:  # noqa: BLE001
            logger.warning("状態図の窓を開けなかった", exc_info=True)

    def _refresh_status_card(self) -> None:
        win = getattr(self, "_state_chart", None)
        if win is not None and win.isVisible():
            try:
                win.refresh(getattr(self._agent, "paju_state", None))
            except Exception:  # noqa: BLE001
                logger.warning("状態図の窓を更新できなかった", exc_info=True)
        snapshot = build_gui_diagnostics(self)
        headline = getattr(self, "_status_headline", None)
        detail = getattr(self, "_status_detail", None)
        readiness = getattr(self, "_status_readiness", None)
        error = getattr(self, "_status_error_label", None)
        if headline is not None:
            headline.setText(snapshot.headline)
        if detail is not None:
            detail.setText(snapshot.detail)
        if readiness is not None:
            readiness.setText(
                f"{snapshot.readiness}\nqueue={snapshot.queue_backlog} | stt_connected={snapshot.realtime_stt_connected}"
            )
        if error is not None:
            error.setText(f"Last error: {snapshot.last_error}" if snapshot.last_error else "")

    def _copy_diagnostics(self) -> None:
        snapshot = build_gui_diagnostics(self)
        QApplication.clipboard().setText(format_gui_diagnostics(snapshot))
        self._log.append_line("📋 Diagnostics copied")

    async def _run_backend_test(self) -> None:
        config = getattr(self, "_config", None) or getattr(
            getattr(self, "_agent", None), "config", None
        )
        if config is None:
            self._log.append_line("[error] Backend test unavailable before configuration")
            return
        self._log.append_line("🧪 Testing backend connection...")
        ok, message = await test_backend_connection(config)
        if ok:
            self._set_last_error(None)
            self._log.append_line(f"✅ Backend OK: {message}")
        else:
            self._set_last_error(f"Backend test failed: {message}")
            self._log.append_line(f"[error] Backend test failed: {message}")

    async def _run_camera_test(self) -> None:
        config = getattr(self, "_config", None) or getattr(
            getattr(self, "_agent", None), "config", None
        )
        if config is None:
            self._log.append_line("[error] Camera test unavailable before configuration")
            return
        self._log.append_line("🧪 Testing camera connection...")
        ok, message = await test_camera_connection_from_config(config)
        if ok:
            self._set_last_error(None)
            self._log.append_line("✅ Camera OK")
        else:
            self._set_last_error(f"Camera test failed: {message}")
            self._log.append_line(f"[error] Camera test failed: {message}")

    async def _run_stt_test(self) -> None:
        config = getattr(self, "_config", None) or getattr(
            getattr(self, "_agent", None), "config", None
        )
        if config is None:
            self._log.append_line("[error] Realtime STT test unavailable before configuration")
            return
        self._log.append_line("🧪 Testing realtime STT connection...")
        ok, message = await test_realtime_stt_connection_from_config(config)
        if ok:
            self._set_last_error(None)
            self._log.append_line(f"✅ Realtime STT OK: {message}")
        else:
            self._set_last_error(f"Realtime STT test failed: {message}")
            self._log.append_line(f"[error] Realtime STT test failed: {message}")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _open_settings(self) -> None:
        config = getattr(self, "_config", None) or getattr(
            getattr(self, "_agent", None), "config", None
        )
        if config is None:
            return
        dlg = SettingsDialog(config, _ENV_PATH, parent=self)
        dlg.exec()

    def _on_restart_stt_clicked(self) -> None:
        self._create_task(self._restart_realtime_stt(reason="manual"))

    def _on_ime_toggle_clicked(self) -> None:
        import subprocess as _sp

        try:
            _sp.run(["fcitx5-remote", "-t"], timeout=1)
        except Exception:
            pass
        self._refresh_ime_btn()
        if hasattr(self, "_input"):
            self._input.setFocus()

    def _refresh_ime_btn(self) -> None:
        btn = getattr(self, "_ime_btn", None)
        if btn is None or not btn.isVisible():
            return
        import subprocess as _sp

        try:
            r = _sp.run(["fcitx5-remote"], capture_output=True, timeout=1)
            active = r.stdout.strip() == b"2"
        except Exception:
            return
        btn.setText("あ" if active else "A")

    def _get_active_speaker(self) -> str:
        """Return the agent's current estimated speaker name, or the fallback label."""
        agent = getattr(self, "_agent", None)
        pmm = getattr(agent, "_pmm", None) if agent is not None else None
        if pmm is not None:
            try:
                st = pmm.speaker_status()
            except Exception:
                st = None
            if st and st.get("name"):
                return str(st["name"])
        return self._companion_display_name

    def _log_input_queued(self, source: str, *, pending: int = 0) -> None:
        """入力を積んだことを残す。**どの入口から来たかを添える。**

        実機で1つの発言に2回答えたとき、キーボードと音声のどちらから積まれたかを
        区別できなかった（音声側は何もログを出していなかった）。

        `pending` は、この呼び出しのあとで積まれる件数である。音声はセッションが積むので
        （`realtime_stt_session._committed_relay`）、表示の口が呼ばれる時点ではまだキューに
        入っていない。1 を渡して、積んでから出すキーボード側と数を揃える。
        """
        qsize = self._input_queue.qsize() + pending
        if qsize >= _GUI_QUEUE_WARN_SIZE:
            logger.warning("GUI input queue backlog: %d（%s）", qsize, source)
        else:
            logger.info("GUI 入力を積んだ（%s・queue=%d）", source, qsize)

    def _on_send(self) -> None:
        if getattr(self, "_agent", None) is None and not getattr(self, "_agent_ready", True):
            self._stream.set_status(getattr(self, "_startup_status", "Initializing familiar-ai..."))
            return
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        self._stream.clear_status()

        # Slash commands (mirrors TUI).
        agent = getattr(self, "_agent", None)
        if text == "/clear":
            if agent is not None:
                agent.clear_history()
            self._log.append_line(_t("history_cleared"))
            return
        if text == "/reload":
            if agent is not None:
                self._create_task(self._do_reload())
            return
        if text == "/cost":
            in_tok = getattr(agent, "_session_input_tokens", 0) if agent else 0
            out_tok = getattr(agent, "_session_output_tokens", 0) if agent else 0
            total = (in_tok / 1_000_000 * 3.0) + (out_tok / 1_000_000 * 15.0)
            self._log.append_line(f"📊 in: {in_tok:,}  out: {out_tok:,}  💰 ${total:.4f}")
            return
        if text.startswith("/btw "):
            question = text[5:].strip()
            if question and agent is not None:
                self._create_task(self._run_btw(question))
            return

        # Detect speaker prefix (e.g. "パパ ▶ message") and update active speaker.
        if agent is not None:
            _, speaker = parsing.extract_speaker_prefix(text)
            if speaker:
                agent._persons.set_active(speaker)

        # 会話ログに出すのは、ループの門が受けたときだけ（`_on_heard`・出-au 段 1-4）。
        self._input_queue.put_nowait(KeyText(text))  # 届いた時刻を付ける（出-au 段 1-1）
        self._log_input_queued("keyboard")

    async def _do_reload(self) -> None:
        """`/reload`——`.env` を読み直し、常時集音を新しい値で作り直す。

        効くのは集音の開始時に読まれるものだけ（マイク機器・`AUDIO_INPUT_GAIN`・`STT_*`・
        担い手）。以前は `agent.reload_md_files` を呼んでいたが、そのメソッドは無かった。
        """
        # 素の .env → 上書き file の順（環-n）。path は明示で渡す（暗黙に本物の .env を読ませない・環-r）。
        report = reload_env(settings_env_path())
        self._log.append_line(report.summary())
        if not report.found:
            return
        old = self._realtime_stt
        if old is not None:
            try:
                await asyncio.wait_for(old.stop(), timeout=2.0)
            except Exception as exc:
                logger.warning("古い常時集音を止められなかった: %s", exc)
        self._realtime_stt = create_realtime_stt_controller()
        self._realtime_stt_task = None
        if self._realtime_stt is None:
            self._log.append_line("🎤 Realtime STT OFF（REALTIME_STT が偽）")
            return
        await self._start_realtime_stt()

    async def _run_btw(self, question: str) -> None:
        agent = getattr(self, "_agent", None)
        if agent is None:
            return
        answer = await agent.backend.complete(question, max_tokens=300)
        self._log.append_line(f"[{self._agent_display_name}] {answer}")

    def _on_realtime_stt_partial(self, text: str) -> None:
        """Display partial STT transcript while idle."""
        if self._closing:
            return
        partial = text.strip()
        if not partial:
            return
        if self._agent_running or self._stream.has_content():
            return
        self._stream.set_status(f"🎤 {partial}")

    def _on_realtime_stt_committed(self, text: str) -> None:
        """確定した書き起こしを受け取る。**ここでキューへ積まず、会話ログにも出さない。**

        会話ログに出すのは、ループの門が受けた入力だけ（`_on_heard`・出-au 段 1-4）。ここで出すと、窓の外で
        捨てる声（テレビ・家族の話）も「聞いた」ように見える。

        積むのはセッション側（`realtime_stt_session._committed_relay`）で、この口を呼んだ
        直後に `_committed_queue.put()` を行う。その `_committed_queue` は `_input_queue`
        そのものなので、ここでも積むと1つの発言が必ず2件になり、ターンが2回走る。

        **重複もここでは落とさない。** 入力は別の口から入るので、ここで落としても入力は
        止まらず、画面に出ないのにエージェントが答える食い違いになる。書き起こしどうしの
        重複は、両方の口より前にあるセッション側（3 秒の窓と `VoiceLoopGuard`）が済ませる。
        """
        if self._closing:
            return
        spoken = text.strip()
        if not spoken:
            return
        self._stream.clear_status()
        self._log_input_queued("stt", pending=1)

    def _on_heard(self, text: str, heard: bool) -> None:
        """ループの門から「受けた／捨てた」を受ける（出-au 段 1-4）。

        受けた入力だけを会話ログに出す。捨てた入力は、状態の行に「聞いていない」を**次の入力か状態が来るまで**
        出す（本人の決定 2026-09-26）。打った文字が消えたように見えないためで、会話ログには載せない。
        """
        if self._closing:
            return
        body = str(text).strip()
        if not body:
            return
        if heard:
            self._log.append_line(f"[{self._get_active_speaker()}] {body}")
        else:
            self._stream.set_status(f"🎤 聞いていない：{body}")

    def _on_realtime_stt_restart(self, reason: str) -> None:
        if self._closing:
            return
        label = "watchdog" if reason == "watchdog_loop" else reason
        self._log.append_line(f"🎤 Realtime STT restarting ({label})")

    async def _start_realtime_stt(self) -> None:
        """Initialize realtime STT and feed transcripts into the GUI input queue."""
        assert self._realtime_stt is not None
        self._watched_stt = self._realtime_stt
        try:
            loop = asyncio.get_event_loop()
            self._realtime_stt.on_partial = self._on_realtime_stt_partial
            self._realtime_stt.on_committed = self._on_realtime_stt_committed
            self._realtime_stt.on_restart = self._on_realtime_stt_restart
            await self._realtime_stt.start(loop, self._input_queue)
            self._set_last_error(None)
            # 担い手はセッションに聞く。ここで名前を持つと、`STT_ENGINE` を切り替えた
            # ときに表示だけ古いまま残る（実際に ElevenLabs の固定文字列が残っていた）。
            self._log.append_line(f"🎤 Realtime STT ON ({self._realtime_stt.engine_label})")
        except Exception as exc:
            logger.warning("Realtime STT init failed: %s", exc)
            self._set_last_error(f"Realtime STT init failed: {exc}")
            self._log.append_line(f"[error] Realtime STT init failed: {exc}")
            self._realtime_stt = None
            restart_btn = getattr(self, "_restart_stt_btn", None)
            if restart_btn is not None:
                restart_btn.setEnabled(False)

    async def _run_device_watch(self, agent) -> None:
        """機器の見張り（知-bv・`設計方針_機器の見張り`）。スピーカー、マイク、カメラを間をおいて確かめ、直す。

        マイクは聞き取りを始め直して開き直す。聞き取りは設定の読み直しで作り直され、始めるのに失敗すると
        `_realtime_stt` から外れるので、毎回 `_watched_stt` を引く。機器の名前も毎回引く（読み直しに付いていく）。
        """
        from .config import DeviceWatchConfig
        from .io import device_watch

        from .tools.audio_devices import device_name

        def output_name() -> str:
            return device_name()

        def mic_age() -> "float | None":
            controller = getattr(self, "_watched_stt", None)
            if controller is None:
                return None
            return controller.mic_audio_age(device_name())

        async def mic_restart() -> bool:
            controller = getattr(self, "_watched_stt", None)
            if controller is None:
                return False
            if not await controller.restart(reason="device-watch"):
                return False
            self._realtime_stt = controller
            return True

        cfg = DeviceWatchConfig()
        items = device_watch.build_items(
            device_name=output_name,
            mic_age=mic_age,
            mic_restart=mic_restart,
            camera=getattr(agent, "_camera", None),
            cfg=cfg,
        )
        try:
            await device_watch.run(items, cfg=cfg)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("機器の見張りが止まった")

    async def _restart_realtime_stt(self, reason: str = "manual") -> None:
        controller = self._realtime_stt
        if controller is None:
            self._log.append_line("[error] Realtime STT is not configured")
            return
        try:
            restarted = await controller.restart(reason=reason)
        except Exception as exc:
            logger.warning("Realtime STT restart failed: %s", exc)
            self._set_last_error(f"Realtime STT restart failed: {exc}")
            self._log.append_line(f"[error] Realtime STT restart failed: {exc}")
            return
        if restarted:
            self._set_last_error(None)
            self._log.append_line("🎤 Realtime STT restarted")
        else:
            self._log.append_line("[error] Realtime STT restart unavailable before startup")

    def _on_cancel_clicked(self) -> None:
        self._cancel_turn(reason="user")

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self._cancel_turn(reason="user")
            event.accept()
            return
        super().keyPressEvent(event)

    def _cancel_turn(self, reason: str = "user") -> None:
        """Cancel current turn if running, and abort the open request (環-j).

        reason: "user" (explicit cancel) or "shutdown" (window/app exit).

        会話入力の `Future` は最初の反復で解決するので、調べものを投げた時点で GUI のターンは
        終わる。続きの反復は駆動体の上で回るので、ターンのタスクを cancel するだけでは届かない。
        求めが開いていれば `agent.interrupt()` で丸ごと打ち切る。
        """
        request_open = getattr(self, "_request_open", False)
        if not self._agent_running and not request_open:
            return
        self._cancel_requested = True
        if self._agent_task and not self._agent_task.done():
            self._agent_task.cancel()
        agent = getattr(self, "_agent", None)
        if request_open and agent is not None:
            from .loop.event_loop import CLOSED_BY_SHUTDOWN

            why = CLOSED_BY_SHUTDOWN if reason == "shutdown" else "停止ボタン"
            self._create_task(agent.interrupt(reason=why))
        if reason == "user":
            self._log.append_line("[interrupted]")
        logger.info("GUI turn cancel requested (%s), queue=%d", reason, self._input_queue.qsize())

    def _on_request_state(self, open_: bool) -> None:
        """ループから「求めが開いた／閉じた」を受ける（環-j）。停止ボタンはこれにも従う。"""
        self._request_open = bool(open_)
        self._stop_btn.setEnabled(self._agent_running or self._request_open)

    def _set_turn_ui_state(self, running: bool) -> None:
        self._stop_btn.setEnabled(running or getattr(self, "_request_open", False))

    def _thinking_status_text(self, elapsed_sec: int) -> str:
        """Status line shown while waiting for the first response chunk."""
        return _t(
            "thinking_status",
            name=self._agent_display_name,
            seconds=str(elapsed_sec),
        )

    @staticmethod
    def _startup_status_text(elapsed_sec: int) -> str:
        """Status line shown while first-turn startup work is in progress."""
        return f"{_t('initializing')}... ({elapsed_sec}s)"

    # ------------------------------------------------------------------
    # Agent loop
    # ------------------------------------------------------------------

    def _tick_drives(self, dt: float) -> "tuple[DriveFiring, AiDrivers] | None":
        """4 欲求の 1 tick（現 mood で蓄積・発火・放電）を drive5 へ永続化。

        戻り値＝(発火, 蓄積後・放電前の drives)。放電は案A（発火時・`dd.tick` 内）。
        呼び出し側（idle ループ）は autonomous ON のとき発火軸を選び自発ターンへ繋ぐ。
        dt は前 tick からの実経過秒。失敗は degrade（アイドルを落とさない）＝None。
        """
        if dt <= 0.0:
            return None
        try:
            from .core import drive_dynamics as dd
            from .db import get_db
            from .drive_register import load_drives, save_drives
            from .mood_register import load_current_mood

            mood = load_current_mood()  # 自己接続で db.lock を取り、抜ける（再入回避）
            db = get_db()
            with db.lock:
                conn = db.conn()
                drives = load_drives(conn)
                accumulated = dd.accumulate(
                    drives, mood, dt=dt
                )  # 放電前＝スナップショット/順位付け用
                firing = dd.fired(accumulated)
                persisted = dd.discharge(accumulated, firing) if firing.any else accumulated
                save_drives(conn, persisted)
                conn.commit()
            if firing.any:
                logger.info("Drive fired: %s", firing)
            # 計測（#1 感情ループ閉じ）：mood・g_D・drive の推移を ~60秒ごとに1行で観測する。
            _now = time.time()
            if _now - getattr(self, "_last_drive_obs", 0.0) >= 60.0:
                self._last_drive_obs = _now
                g = dd.g_d(mood)
                logger.debug(
                    "DRIVE obs: mood=(%.2f,%.2f,%.2f,%.2f) "
                    "g_D(seek=%.3f,safe=%.3f,bond=%.3f,rest=%.3f) "
                    "drive(seek=%.2f,safe=%.2f,bond=%.2f,rest=%.2f)",
                    mood.p,
                    mood.pn,
                    mood.a,
                    mood.dom,
                    g.seeking,
                    g.safety,
                    g.bond,
                    g.rest,
                    accumulated.seeking,
                    accumulated.safety,
                    accumulated.bond,
                    accumulated.rest,
                )
            return firing, accumulated
        except Exception as e:  # noqa: BLE001
            logger.warning("drive tick failed: %s", e)
            return None

    async def _process_queue(self) -> None:
        """Dequeue user messages and run the agent."""
        while True:
            try:
                # 止めるときのキャンセルを消さない待ち方（環-aa・3.11 の `wait_for` は消すことがある）。
                text = await wait_within(self._input_queue.get(), IDLE_CHECK_INTERVAL)
            except asyncio.TimeoutError:
                # 入力を待つあいだの自発的な動きは、T（Tonic）が drive を回して QA へ積み、
                # 完了は QC へ届く。GUI は入力を待つだけにする。
                continue

            if text is None:
                break
            while (
                not getattr(self, "_agent_ready", True)
                and getattr(self, "_agent", None) is None
                and not self._closing
                and not getattr(self, "_agent_init_failed", False)
            ):
                await asyncio.sleep(0.05)
            if not getattr(self, "_agent_ready", True) and getattr(self, "_agent", None) is None:
                break
            logger.debug(
                "GUI dequeued input (remaining queue=%d, running=%s)",
                self._input_queue.qsize(),
                self._agent_running,
            )
            await self._run_agent(text)

    @staticmethod
    def _should_show_agent_fallback(display: str) -> bool:
        """Return True if raw fallback text should be painted into the chat log.

        Fallback text（say() が一度も呼ばれなかったときの素のテキスト）は空でなければ出す。
        以前は自発ターン（旧 15 欲求の `desire_name`）で抑えていたが、その経路は環-d で撤去した。
        """
        return bool(display)

    async def _run_agent(self, user_input: str, inner_voice: str = "") -> None:
        if self._agent is None:
            self._stream.set_status(self._startup_status)
            return
        turn_started = time.perf_counter()
        self._agent_running = True
        self._cancel_requested = False
        self._set_turn_ui_state(True)
        self._refresh_status_card()
        logger.info(
            "GUI turn start (user_input=%d chars, inner_voice=%s, queue=%d)",
            len(user_input),
            bool(inner_voice),
            self._input_queue.qsize(),
        )

        # 起動直後かどうかは埋め込みの準備だけで決める（話した回数は旧 `run()` が数えていて、撤去後はいつも 0 だった）。
        phase = "startup" if not self._agent.is_embedding_ready else "thinking"
        phase_started = time.perf_counter()
        thinking_timer = QTimer(self)
        thinking_timer.setInterval(200)

        def _update_thinking_status() -> None:
            nonlocal phase_started
            if self._stream.has_content():
                return
            elapsed = int(time.perf_counter() - phase_started)
            if phase == "startup":
                self._stream.set_status(self._startup_status_text(elapsed))
            else:
                self._stream.set_status(self._thinking_status_text(elapsed))

        thinking_timer.timeout.connect(_update_thinking_status)
        _update_thinking_status()
        thinking_timer.start()

        say_fired = False

        def on_text(chunk: str) -> None:
            if say_fired:
                # Discard post-say text: LLMs often re-emit say() content as plain
                # text after the tool call (with audio tags intact). Suppressing it
                # prevents the raw tagged text from appearing below the clean version.
                return
            self._stream.clear_status()
            self._stream.append_chunk(chunk)

        def on_action(name: str, tool_input: dict) -> None:
            nonlocal say_fired
            if name == "say":
                # Discard pre-say text, then commit each say() immediately so
                # multiple calls all appear in order rather than overwriting.
                say_fired = True
                self._stream.discard()
                raw = str(tool_input.get("text", ""))
                clean = clean_spoken_text(raw)
                if clean:
                    self._log.append_line(f"[{self._agent_display_name}] {clean}")
            else:
                self._log.append_action(name, tool_input)
            if name == "look":
                self._request_look_preview(tool_input.get("degrees"))

        try:
            self._agent_task = self._create_task(
                self._agent.run(
                    user_input,
                    on_action=on_action,
                    on_text=on_text,
                )
            )
            final_text = await self._agent_task
            committed = self._stream.commit_and_clear()
            # When say() was called, the spoken content is already in the log
            # (clean, tags stripped). Suppress final_text to avoid the LLM's
            # post-say text echo (same content with raw audio tags) appearing again.
            if not say_fired:
                display = clean_spoken_text(committed.strip() or final_text.strip())
                if self._should_show_agent_fallback(display):
                    self._log.append_line(f"[{self._agent_display_name}] {display}")
        except asyncio.CancelledError:
            self._stream.commit_and_clear()
            if not self._cancel_requested:
                self._log.append_line("[interrupted]")
        except Exception as exc:
            logger.exception("Agent run error")
            self._set_last_error(str(exc))
            self._log.append_line(f"[error] {exc}")
        finally:
            thinking_timer.stop()
            self._stream.clear_status()
            self._agent_task = None
            self._agent_running = False
            self._set_turn_ui_state(False)
            self._refresh_status_card()
            logger.info(
                "GUI turn end (duration=%.2fs, cancelled=%s, queue=%d)",
                time.perf_counter() - turn_started,
                self._cancel_requested,
                self._input_queue.qsize(),
            )
            self._cancel_requested = False

    async def _show_init_status(self) -> None:
        """Update status until the agent and embedding model are ready."""
        start = time.time()
        while not self._closing:
            elapsed = int(time.time() - start)
            agent = getattr(self, "_agent", None)
            if getattr(self, "_agent_init_failed", False):
                return
            if agent is None:
                self._set_startup_status(f"{_t('initializing')} agent... ({elapsed}s)")
            elif not agent.is_embedding_ready:
                self._set_startup_status(f"{_t('initializing')} memory... ({elapsed}s)")
            else:
                break
            await asyncio.sleep(0.5)
        if self._closing or getattr(self, "_agent", None) is None:
            return
        try:
            check_embedding_fatal(self._agent)  # #10：埋め込み読込失敗は致命
        except FatalStartupError as e:
            self._fatal_dialog(str(e))
            return
        elapsed = int(time.time() - start)
        self._log.append_line(f"✅ {_t('initializing_done')} ({elapsed}s)")
        with contextlib.suppress(Exception):  # 出力機器のミキサーが低ければ知らせる（環-q）
            note = self._agent.audio_volume_note() if self._agent is not None else ""
            if note:
                self._log.append_line(note)
        self._stream.clear_status()
        self.setWindowTitle(f"familiar-ai  {__version__}")

    def _fatal_dialog(self, message: str) -> None:
        """#10：致命的な起動失敗をダイアログで示し、閉じて後片付けが済んだらアプリを終える。

        待たずに返る（ダイアログは開いたまま）。先に後片付けを始め、自律と書き起こしを止める（壊れた記憶のまま話さない）。
        終えるのは、ダイアログが閉じ、かつ後片付けが済んだとき（先に済んだほうを `_finalize_close` が待つ）。
        """
        logger.error("Fatal startup: %s", message)
        self._agent_init_failed = True
        with contextlib.suppress(Exception):
            self._set_startup_status("起動できません")
            self._set_input_enabled(False)
        self._ensure_shutdown_task()
        try:
            from PySide6.QtWidgets import QMessageBox

            from PySide6.QtCore import Qt, QTimer

            # 自分から閉じる（環-ax）。誰もいないときにパソコンを起動し直しても、開いたままで起こし直しを止めない。
            # 時間切れで閉じたときだけ 1 で終わって起こし直させる。人が閉じた、`kill` で止めたときは 0（止める）。
            box = QMessageBox(QMessageBox.Icon.Critical, "起動できません", message, parent=self)
            box.setObjectName(_FATAL_BOX)
            box.setWindowModality(Qt.WindowModality.ApplicationModal)

            def _timed_out() -> None:
                if not box.isVisible():
                    return  # 人が先に閉じた。あとから来た時計で起こし直しにしない
                self._restart_on_exit = True
                box.done(0)

            def _closed(_code: int) -> None:
                # ふつうに閉じるのと同じ道で終える。後片付けが済んでいなければ、済んだときに `_finalize_close` が閉じる
                self.close()

            # `exec()`（入れ子の輪）では開かない。呼び手は非同期の仕事で、入れ子の輪のあいだ qasync がほかの仕事
            # （書き起こしの音の送り）へ入れず、毎回「Cannot enter into task」を残す（11/14 に 10 分で 6,068 回）。
            # `open()` も使わない（モーダルを窓だけに戻す）。
            box.finished.connect(_closed)
            QTimer.singleShot(int(FATAL_DIALOG_SEC * 1000), _timed_out)
            box.show()
        except Exception:  # noqa: BLE001
            # ダイアログを出せない環境（ヘッドレス等）でも致命は伝える。
            print(f"[致命的エラー] {message}", file=sys.stderr)

    def _on_autonomous_action(self, name: str, tool_input: dict) -> None:
        """人の発話を待たずに出た発話（自発・メモ・タイマー）を吹き出しに載せる。"""
        if name != "say":
            self._log.append_action(name, tool_input)
            return
        clean = clean_spoken_text(str(tool_input.get("text", "")))
        if clean:
            self._log.append_line(f"[{self._agent_display_name}] {clean}")

    async def _initialize_agent(self) -> None:
        """Build EmbodiedAgent after the window is already visible."""
        self._set_startup_status(f"{_t('initializing')} agent...")
        self._startup_status_task = self._create_task(self._show_init_status())
        try:
            from .agent import EmbodiedAgent  # noqa: PLC0415

            agent = await asyncio.to_thread(EmbodiedAgent, self._config)
            self._agent = agent
            # Refresh display name from ME.md now that the agent has loaded it.
            agent_name = (getattr(self._config, "agent_name", "") or "").strip()
            current = getattr(self, "_agent_display_name", "")
            if agent_name and agent_name != current:
                self._agent_display_name = agent_name
                setattr(self._log, "_agent_label", agent_name)
            if not agent.is_embedding_ready:
                self._set_startup_status(f"{_t('initializing')} memory...")
            self._agent_ready = True
            # 自律の側（I・T・在席センサ・動体イベント）を、人の発話を待たずに回し始める。
            # ここで立てないと、話しかけるまで在席も drive も一切動かない。
            await agent.start_autonomy()
            # 自発の発話の出口を、人の発話を待たずに結ぶ（2026-09-15・メモの初回が画面に出なかった）。
            with contextlib.suppress(Exception):
                agent.set_output(None, on_action=self._on_autonomous_action)
            # 求めが開いているあいだ停止ボタンを効かせる（環-j）。
            with contextlib.suppress(Exception):
                agent.set_request_state_listener(self._on_request_state)
            # 受けた入力だけを会話ログに出す（出-au 段 1-4）。
            with contextlib.suppress(Exception):
                agent.set_heard_listener(self._on_heard)
            self._set_last_error(None)
            self._set_input_enabled(True)
            if self._realtime_stt and self._realtime_stt_task is None:
                self._realtime_stt_task = self._create_task(self._start_realtime_stt())
            if getattr(self, "_device_watch_task", None) is None:
                self._device_watch_task = self._create_task(self._run_device_watch(agent))
        except FatalStartupError as e:
            # #10：致命的な起動失敗（DB 接続不可等）はダイアログで示して終了。
            self._agent_init_failed = True
            self._fatal_dialog(str(e))
            return
        except Exception as exc:
            self._agent_init_failed = True
            logger.exception("Agent initialization failed")
            self._set_startup_status("Initialization failed")
            self._set_last_error(f"Agent initialization failed: {exc}")
            self._log.append_line(f"[error] Agent initialization failed: {exc}")
            self._set_input_enabled(False)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # type: ignore[override]
        chart = getattr(self, "_state_chart", None)
        if chart is not None:
            chart.close()  # 状態図の窓が残ってアプリが終わらない、を避ける（環-bb 三段目）
        if self._shutdown_done:
            event.accept()
            return
        if self._shutdown_requested:
            event.ignore()
            return
        self._shutdown_requested = True
        self._closing = True
        self.setEnabled(False)
        self.setWindowTitle(f"familiar-ai  {__version__}  ⏳ shutting down...")
        self._ensure_shutdown_task()
        event.ignore()

    def _ensure_shutdown_task(self) -> asyncio.Task[None]:
        if self._shutdown_task is not None:
            # 1 度だけ（済んだあとの `aboutToQuit` で、閉じた agent をもう一度閉じない）
            return self._shutdown_task
        self._shutdown_task = self._create_task(self._shutdown())
        self._shutdown_task.add_done_callback(lambda _task: self._finalize_close())
        return self._shutdown_task

    def _finalize_close(self) -> None:
        if not self._shutdown_done:
            return
        box = self.findChild(QMessageBox, _FATAL_BOX)
        if box is not None and box.isVisible():
            return  # 起動の失敗のダイアログが開いている。閉じたら（`_fatal_dialog`）終える
        self.close()

    def _report_event_loop_lag(self) -> None:
        now = time.perf_counter()
        watch = getattr(self, "_stall_watch", None)
        if watch is not None:
            watch.beat()
        elapsed = now - self._last_lag_tick
        self._last_lag_tick = now
        lag = elapsed - _GUI_LOOP_LAG_CHECK_SEC
        if lag > _GUI_LOOP_LAG_WARN_SEC:
            logger.warning(
                "GUI event-loop lag detected: %.3fs (queue=%d running=%s)",
                lag,
                self._input_queue.qsize(),
                self._agent_running,
            )

    async def _shutdown(self) -> None:
        """Best-effort async cleanup on window close. 途中で失敗しても済んだことにする（閉じられないまま残さない）。"""
        try:
            await self._shutdown_steps()
        finally:
            self._shutdown_done = True

    async def _shutdown_steps(self) -> None:
        self._lag_timer.stop()
        if getattr(self, "_stall_watch", None) is not None:
            self._stall_watch.stop()
        self._status_timer.stop()
        self._cancel_turn(reason="shutdown")
        watch = getattr(self, "_device_watch_task", None)
        if watch and not watch.done():
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch
        self._device_watch_task = None
        if self._realtime_stt_task and not self._realtime_stt_task.done():
            self._realtime_stt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._realtime_stt_task
        self._realtime_stt_task = None
        if self._realtime_stt:
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(self._realtime_stt.stop(), timeout=2.0)
            self._realtime_stt = None
        if self._look_preview_task and not self._look_preview_task.done():
            self._look_preview_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._look_preview_task
        self._input_queue.put_nowait(None)
        if self._queue_task and not self._queue_task.done():
            self._queue_task.cancel()
        if self._init_task and not self._init_task.done():
            self._init_task.cancel()
        startup_status_task = getattr(self, "_startup_status_task", None)
        if startup_status_task and not startup_status_task.done():
            startup_status_task.cancel()
        try:
            if self._agent_task and not self._agent_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(self._agent_task), timeout=1.0)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    pass
            if self._agent is not None:
                await asyncio.wait_for(self._agent.close(), timeout=3.0)
        except (asyncio.TimeoutError, Exception):
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _install_quit_signals(qt_app: Any) -> None:
    """Ctrl+C（SIGINT）と `kill`（SIGTERM）で、ふつうに閉じる（`aboutToQuit` → 後片付け）。

    以前は SIGINT だけで、`kill` では後片付け（`agent.close()`）が走らず、spotifyd と SBV2 が残った（知-bj・2026-10-17）。
    """
    import signal

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: qt_app.quit())


#: 起動の失敗のダイアログの名前（`_finalize_close` が、開いているかを Qt から読む）。
_FATAL_BOX = "fatal_startup"

#: 起動の失敗のダイアログが自分から閉じるまでの秒（開発側の決定・2026-11-21・環-ax）。時間切れで閉じたら 1 で終わり、
#: run-gui.sh が起こし直す。
FATAL_DIALOG_SEC = 60.0


def run_gui(config: "AgentConfig") -> None:
    """Launch the PySide6 GUI with qasync event loop."""
    # Save terminal settings before Qt takes over. Qt/PySide6 can put the
    # terminal in raw/noecho mode for keyboard handling; without saving and
    # restoring these settings, closing the GUI leaves the launching terminal
    # unable to accept input (fix: run `stty sane` manually, or restart shell).
    _saved_tty = None
    try:
        import termios

        if sys.stdin.isatty():
            _saved_tty = termios.tcgetattr(sys.stdin.fileno())
    except Exception:
        pass

    existing = QApplication.instance()
    if not isinstance(existing, QApplication):
        # 状態図の窓（環-bb 三段目）の Web の部品は、アプリを作る前にこの設定が要る（無いと描けない機械がある）。
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    qt_app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    _apply_global_style(qt_app)
    icon_path = resolve_app_icon_path()
    if icon_path:
        icon = QIcon(str(icon_path))
        if not icon.isNull():
            qt_app.setWindowIcon(icon)

    loop = qasync.QEventLoop(qt_app)
    asyncio.set_event_loop(loop)

    window = FamiliarWindow(config)
    if icon_path:
        icon = QIcon(str(icon_path))
        if not icon.isNull():
            window.setWindowIcon(icon)
    window.show()
    qt_app.aboutToQuit.connect(window._ensure_shutdown_task)

    # Qt's event loop does not yield to CPython's signal-checking mechanism on its own.
    # A periodic no-op timer wakes up the Python interpreter so that SIGINT (Ctrl+C)
    # is processed promptly instead of being silently ignored.
    from PySide6.QtCore import QTimer

    _signal_timer = QTimer()
    _signal_timer.start(200)
    _signal_timer.timeout.connect(lambda: None)
    _install_quit_signals(qt_app)

    with loop:
        loop.run_forever()

    # Restore terminal settings before force-exit so the launching terminal is
    # not left in raw/noecho mode after the GUI closes.
    if _saved_tty is not None:
        try:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, _saved_tty)
        except Exception:
            pass

    # Non-daemon threads (ThreadPoolExecutor from run_in_executor, httpx connection
    # pools, etc.) keep the process alive after the Qt event loop exits.
    # Force-exit so the CMD window closes cleanly — same pattern as the REPL.
    # 起動に失敗した回は 1 で終わる（環-ax）。0 だと run-gui.sh は「画面を閉じた」と見て起こし直さない。
    # 止める途中の返事が控えの声を起こしていたら、残さず止める（環-by）。
    from .tools.tts import stop_sbv2_server

    stop_sbv2_server()
    os._exit(_exit_code(window))


def _exit_code(window: object) -> int:
    """GUI の終了コード。起動の失敗のダイアログが時間切れで閉じた回だけ 1（run-gui.sh が待って起こし直す）、
    ほかは 0（画面を閉じた、`kill`、人がダイアログを閉じた。どれも止めたとみなす）。"""
    return 1 if getattr(window, "_restart_on_exit", False) else 0


def run_setup_wizard(config: "AgentConfig", env_path: Path | None = None) -> bool:
    """Launch the setup dialog without constructing the full main window."""
    existing = QApplication.instance()
    if not isinstance(existing, QApplication):
        # 状態図の窓（環-bb 三段目）の Web の部品は、アプリを作る前にこの設定が要る（無いと描けない機械がある）。
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    qt_app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    _apply_global_style(qt_app)
    icon_path = resolve_app_icon_path()
    if icon_path:
        icon = QIcon(str(icon_path))
        if not icon.isNull():
            qt_app.setWindowIcon(icon)

    dialog = SettingsDialog(config, env_path or _ENV_PATH, setup_mode=True)
    if icon_path:
        icon = QIcon(str(icon_path))
        if not icon.isNull():
            dialog.setWindowIcon(icon)
    return dialog.exec() == int(QDialog.DialogCode.Accepted)
